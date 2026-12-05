import csv
import json
from pathlib import Path
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from google.cloud import vision
from google.cloud import translate_v2 as translate
import os 
import re
import uuid
import requests
from dotenv import load_dotenv
from pydantic import BaseModel
from collections import Counter
from datetime import datetime


# .envファイルから外部APIキーを読み込む
load_dotenv()
YAHOO_CLIENT_ID = os.getenv("YAHOO_CLIENT_ID") # Yahoo!ショッピングWebAPI
GBIZ_API_TOKEN = os.getenv("GBIZ_API_TOKEN") # 経済産業省gBizINFO

# ファイルパス
TRANS_CACHE_JSON = Path("translation_cache.json")
KOTO_CSV = Path("131083_028_garbage_separation.csv")
COLORS_CSV = Path("colors.csv")
C01_CSV = Path("C01.csv")
BARCODE_CACHE_JSON = Path("barcode_cache.json")
COMPANY_CACHE_JSON = Path("company_cache.json")
RESEARCH_LOGS_CSV = Path("research_logs.csv")
COLLECTED_IMAGES_DIR = Path("collected_images")

# ブランドなしが結果として出る、キャッシュにならないための救済措置
INVALID_BRANDS = {"", "-", "ブランド登録なし", "ノーブランド"}

# 英語の主な素材タグを日本語翻訳
MATERIAL_LABELS = {
    "paper": "紙類", "paper product": "紙類", "cardboard": "段ボール・厚紙",
    "wood": "木製品・木くず",
    "textile": "布類・衣類", "woolen": "布類・衣類", "wool": "布類・衣類",
    "knitting": "布類・衣類", "woven fabric": "布類・衣類", "linens": "布類・シーツ類",
    "plastic": "プラスチック製品",
    "metal": "金属製品",
    "glass": "ガラス製品・びん"
}

# 画像から文字読み取り(企業名取得)を使うかどうか
ENABLE_TEXT_OCR = True
# アンカー定義(CSVに書いていない言い換えや見本と意味が近いならまとめて弾くなどができる)
# ゴミと無関係なノイズ概念を7グループに分けたリスト
NG_CONCEPT_ANCHORS = [
    "ceiling wall floor room architecture building interior lighting",
    "sky cloud weather nature landscape geographical",
    "liquid fluid water droplet solution chemical",
    "font typography graphic design logo brand",
    "barcode 1d barcode qr code label tag",
    "packaging and labeling",
    "advertising advertisement commercial flyer poster brochure marketing",
]

# パッケージ、包装が入っているか認識する見本リスト
PACKAGING_CONCEPT_ANCHORS = [
    "packaging",
    "packaged goods wrapper package",
]

# パッケージ、包装に絞って再検索する場合包装・容器の関連タグを見分ける見本リスト
PACKAGING_CONTEXT_ANCHORS = [
    "packaging",
    "packaged goods wrapper package",
    "box",
    "bag",
    "bottle",
    "can",
    "container",
]

# 「Packaging and labeling」のような抽象的すぎる包装タグを見分ける見本リスト
GENERIC_PACKAGING_ONLY_ANCHORS = [
    "packaging",
    "packaging and labeling",
]

# 江東区CSVから包装・容器関連の品目だけを検索するパターン
PKG_SUBSET_PATTERN = re.compile(
    r"(袋|箱|容器|包装|パック|トレイ|缶|びん|ボトル|チューブ|緩衝材|段ボール|ラップ|ケース|ネット|保護材)"
)

# サーバー起動時にAIモデルや江東区DBのデータを入れるためのボックス
state = {}
# ファイルが存在すれば読み込む
def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
# 辞書データを、日本語が文字化けしない形式に整形してJSONファイルに保存
def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
# ゴミ分類に邪魔な単語(色名と行政機関・組織名)を読み込み、重複のない除外ワードセットを作る
def load_exclusion_sets():
    exclude_words = set()
    if COLORS_CSV.exists():
        with COLORS_CSV.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("name"):
                    exclude_words.add(row["name"].strip().lower())
    if C01_CSV.exists():
        with C01_CSV.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                val = row.get("OriginatingGeneratingCentres_en")
                if val:
                    exclude_words.add(val.strip().lower())
    return exclude_words

# 江東区CSVから品目名に袋・箱・容器などが含まれるかつ、分別区分が粗大ゴミでは無いものを新しいリストにして返す
def extract_packaging_subset(koto_items):
    return [
        item for item in koto_items
        if PKG_SUBSET_PATTERN.search(item["品目"]) and item["分別区分"] != "粗大ごみ"
    ]

# サーバー起動時に1回だけ実行される初期化処理
@asynccontextmanager
async def lifespan(app: FastAPI):
    # AIモデルをメモリに広げる
    print("AIモデルと江東区DBをメモリに読み込み中...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    # 江東区CSVを読み込み、品目・分別区分・備考だけのリストを作成
    koto_items = []
    with KOTO_CSV.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            koto_items.append({
                "品目": row["ゴミの品目"],
                "分別区分": row["分別区分"],
                "備考": row["備考"]
            })
    # 江東区CSVの品目名を集めたリスト
    item_names = [item["品目"] for item in koto_items]

    # パッケージ再検索用のサブセットを作成
    pkg_items = extract_packaging_subset(koto_items)
    # 江東区CSVから袋・箱・容器類(粗大ゴミは除く)品目名を集めたリスト
    pkg_names = [item["品目"] for item in pkg_items]

    # 共有ボックス(state)に格納する
    state["model"] = model # AIモデル
    state["koto_items"] = koto_items # 江東区データ
    state["koto_embeddings"] = model.encode(item_names, normalize_embeddings=True) # 江東区ベクトル
    state["pkg_items"] = pkg_items # 江東区包装サブセット
    state["pkg_embeddings"] = model.encode(pkg_names, normalize_embeddings=True) # 包装サブセットベクトル
    state["ng_embeddings"] = model.encode(NG_CONCEPT_ANCHORS, normalize_embeddings=True) # NGベクトル
    state["packaging_embeddings"] = model.encode(PACKAGING_CONCEPT_ANCHORS, normalize_embeddings=True) # 包装検出用ベクトル
    state["packaging_context_embeddings"] = model.encode(PACKAGING_CONTEXT_ANCHORS, normalize_embeddings=True) # 包装コンテキスト判定用ベクトル
    state["generic_pack_embeddings"] = model.encode(GENERIC_PACKAGING_ONLY_ANCHORS, normalize_embeddings=True) # 超汎用的包装タグ判別用ベクトル
    state["exclude_words"] = load_exclusion_sets() # 除外ワード
    state["trans_cache"] = load_json(TRANS_CACHE_JSON) # 翻訳キャッシュ
    state["barcode_cache"] = load_json(BARCODE_CACHE_JSON) # バーコード&GS1キャッシュ
    state["company_cache"] = load_json(COMPANY_CACHE_JSON) # 企業名テキスト検索用キャッシュ
    # 起動準備完了、サーバーの受付開始
    print("サーバー準備完了！")
    yield
# サーバー初期化処理を組み込んだFastAPIサーバーを作成
app = FastAPI(lifespan=lifespan)

# どのアプリ、通信方法、ヘッダー情報でも受け入れ可能にする
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Flutterから受け取るJSONの形を定義(バーコード用)
class BarcodeRequest(BaseModel):
    jan_code: str # 読み取った数字

class BarcodeConfirmRequest(BaseModel):
    jan_code: str # 確定したバーコード番号
    brand: str # 確定したブランド名
    product_name: str # キャッシュJSONで確認用の商品名

# テキスト検索・企業名検索・研究ログ保存用のリクエスト形式
class TextSearchRequest(BaseModel):
    query: str # ユーザーが品目検索欄に入力した文字

class CompanySearchRequest(BaseModel):
    query: str # ユーザーが企業検索欄に入力した文字

class ResearchLogRequest(BaseModel):
    input_method: str # 検索方法(画像を撮る、元々の写真を使う、テキスト検索)
    item_method: str # 品目の決め方
    item: str # 決まった品目名
    category: str # 分別区分
    brand: str # 決まったブランド名
    brand_method: str # 企業名の特定方法
    jan_code: str = "" # 使ったJANコード
    corporate_number: str = "" # gBizINFOの法人番号
    unknown_reason: str = "" # 不明理由
    image_file: str = "" # 画像ファイル
    location: str = "" # gBizINFOの企業住所


# パッケージ裏面から正式な企業名をすべて抽出する（重複排除・出現順）
def extract_companies_from_text(full_text: str) -> list[str]:
    if not full_text: # 1文字もない場合は空で返す
        return []
    # 連続する空白・タブ・全角スペースを1つの半角スペースに正規化（改行は残す）
    normalized = re.sub(r"[ \t\u3000]+", " ", full_text)
    # 株式会社、有限会社などの表記揺れ対策
    corp_suffix = r"(?:株式会社|有限会社|合同会社|\(株\)|（株）|㈱)"
    # 会社名取得で使える文字(漢字、ひらがな、カタカナ、英数字、記号)
    corp_name_chars = r"[一-龥ぁ-んァ-ヶA-Za-z0-9・＆&ー－\-]"
    patterns = [
        # 「製造者」「販売者」などの表記に続く法人名を優先して抽出
        rf"(?:製造者|販売者|輸入者|発売元|製造所)\s*[:：]?\s*([^\n]{{2,30}}?{corp_suffix}|{corp_suffix}[^\n]{{1,30}})",
        # 見出し語が取れない場合は、テキスト中の法人名パターンにフォールバック
        rf"({corp_name_chars}{{2,20}}{corp_suffix}|{corp_suffix}{corp_name_chars}{{1,20}})",
    ]
    found = []
    seen = set()
    # patternsの2ステップを順番に実行
    for pat in patterns:
        # 一致内容を取得
        for m in re.finditer(pat, normalized):
            company = re.sub(r"\s+", "", m.group(1)).strip(" :：・")
            # 「(株)」の表記ゆれを防ぎ、すべて「株式会社」に合わせる
            company = company.replace("㈱", "株式会社").replace("(株)", "株式会社").replace("（株）", "株式会社")
            # 短すぎ、長すぎ、重複を除いてリスト(found)に追加
            if 3 <= len(company) <= 30 and company not in seen:
                seen.add(company)
                found.append(company)
    return found

# 抽出リストの先頭（最有力1社）を返す
def extract_company_from_text(full_text: str) -> str:
    companies = extract_companies_from_text(full_text)
    return companies[0] if companies else "-"


# 画像解析
def detect_labels_vision_bytes(content: bytes):
    # Google Vision APIと通信する窓口
    client = vision.ImageAnnotatorClient()
    # 届いた画像データをGoogle Vision APIに送る
    image = vision.Image(content=content)
    # Google Vision APIへの解析メニュー
    features = [
        vision.Feature(type_=vision.Feature.Type.LABEL_DETECTION, max_results=20), # ラベル検出(写真全体の要素や素材)20件
        vision.Feature(type_=vision.Feature.Type.OBJECT_LOCALIZATION, max_results=5), # 物体検出(写真内の物の名前、位置)5件
        vision.Feature(type_=vision.Feature.Type.WEB_DETECTION, max_results=5), # Web検出(Google検索の知識から推測する関連語)5件
        vision.Feature(type_=vision.Feature.Type.LOGO_DETECTION, max_results=3), # ロゴ3件
    ]
    # 企業名OCR(文字読み取り)が有効な場合は文字認識（TEXT_DETECTION）も同時に実行する
    if ENABLE_TEXT_OCR:
        features.append(vision.Feature(type_=vision.Feature.Type.TEXT_DETECTION, max_results=1)) # 最大1件

    # Google Vision APIが返した結果
    response = client.annotate_image(request=vision.AnnotateImageRequest(image=image, features=features))
    # Google Vision APIからエラーが返ってきたら処理を止める
    if response.error.message:
        raise Exception(f"Vision API Error: {response.error.message}")

    # 別々の解析結果を1つの辞書{タグ名: スコア}に合体する
    merged = {} 
    # ラベル検出結果を全て登録
    for lb in response.label_annotations:
        merged[lb.description] = round(lb.score, 4)
    # 物体検出の結果でまだ無い場合は登録、既存より結果が高い場合は上書き
    for obj in response.localized_object_annotations:
        score = round(obj.score, 4)
        if obj.name not in merged or score > merged[obj.name]:
            merged[obj.name] = score
    # Web検出の結果を1つずつ見て、名前がありスコア0.65以上なら上限を0.95に丸めて(Web検出で1.0を超える数値が出る可能性があるため)、未登録タグなら追加
    if response.web_detection and response.web_detection.web_entities:
        for ent in response.web_detection.web_entities:
            if ent.description and ent.score >= 0.65:
                norm_score = round(min(ent.score, 0.95), 4)
                if ent.description not in merged:
                    merged[ent.description] = norm_score
    # 合体した辞書(merged)をスコアが高い順に並べてリスト化する
    sorted_tags = [{"description": k, "score": v} for k, v in sorted(merged.items(), key=lambda x: x[1], reverse=True)]
    # ロゴ名のリスト
    logos = [logo.description for logo in response.logo_annotations]
    # テキスト読み取り結果の全文（最初の要素が画像全体の文字テキスト）
    ocr_text = response.text_annotations[0].description if response.text_annotations else ""
    return sorted_tags, logos, ocr_text

# 画像から出たタグのリスト受け取り
def translate_missing_tags(tags):
    # 共有ボックス(state)から、翻訳キャッシュ辞書を取り出す
    trans_cache = state["trans_cache"]
    # 日本語の文字が含まれてないかつまだ翻訳キャッシュ辞書に登録されてない英単語を抽出
    needed = [
        t["description"] for t in tags
        if not any("\u3000" <= ch <= "\u9fff" for ch in t["description"])
        and t["description"] not in trans_cache
    ]
    # 未翻訳の英単語があれば一括翻訳
    if needed:
        # 重複を消す
        needed = list(set(needed))
        # Google Cloud Translation APIのクライアント作成
        translate_client = translate.Client()
        # 未翻訳リストを日本語に翻訳
        result = translate_client.translate(needed, target_language="ja")
        # 英語と翻訳結果をメモリ上の翻訳キャッシュ辞書に追加
        for en, res in zip(needed, result):
            trans_cache[en] = res["translatedText"]
        # サーバー再起動時も使えるようにtranslation_cache.jsonに保存
        save_json(TRANS_CACHE_JSON, trans_cache)


# 共有ボックス(state)からモデル、江東区DBを取り出し、英語・日本語の両ベクトルで類似度を計算、平均化。スコアが高い上位3件の品目・分別区分・備考・類似度を返す
def search_koto_rules_hybrid(query_en, query_ja, top_k=3):
    model = state["model"]
    koto_items = state["koto_items"]
    koto_embeddings = state["koto_embeddings"]

    # 英語と日本語のクエリのベクトル化
    vec_en = model.encode([query_en], normalize_embeddings=True)
    vec_ja = model.encode([query_ja], normalize_embeddings=True)
    # 英語と日本語でそれぞれ江東区の全品目全てと類似度計算
    sim_en = np.dot(koto_embeddings, vec_en.T).squeeze()
    sim_ja = np.dot(koto_embeddings, vec_ja.T).squeeze()
    # 英語と日本語それぞれの結果を平均化
    blended_sim = (sim_en + sim_ja) / 2.0

    # 点数が高い順に上位k件(3件)の番号を取り出す
    top_indices = np.argsort(blended_sim)[::-1][:top_k]
    # 上位k件(3件)の品目・分別区分・備考・類似度を辞書リストで返す
    return [{
        "item": koto_items[idx]["品目"],
        "category": koto_items[idx]["分別区分"],
        "memo": koto_items[idx]["備考"],
        "similarity": round(float(blended_sim[idx]), 4)
    } for idx in top_indices]


# 包装・容器サブセットだけを対象に、Vision APIのタグ（コンテキスト＋品目）で再検索する
def search_koto_packaging_subset(ctx_tags, obj_tags, top_k=3):
    # 手がかりなし(タグなし)なら空で返す
    if not ctx_tags and not obj_tags:
        return []
    model = state["model"]
    pkg_items = state["pkg_items"]
    pkg_embeddings = state["pkg_embeddings"]
    generic_pack_embeddings = state["generic_pack_embeddings"]
    trans_cache = state["trans_cache"]

    # 包装・形状・素材に関するタグを英語、日本語、スコアの3点のリストの組に整える
    ctx_pairs = [
        (t["description"], trans_cache.get(t["description"], t["description"]), t["score"])
        for t in ctx_tags
    ]
    # 抽象的なタグを除いた、具体的な容器・素材タグ
    specific_ctx = []
    # 抽象的な包装、パッケージタグを取り除く
    for en, ja, sc in ctx_pairs:
        v = model.encode([en.lower()], normalize_embeddings=True)
        # 具体的な包装、パッケージタグをリストに加える
        if float(np.max(np.dot(generic_pack_embeddings, v.T))) < 0.85:
            specific_ctx.append((en, ja, sc))
    # 物体タグの上位4件をリスト化
    obj_pairs = [
        (t["description"], trans_cache.get(t["description"], t["description"]), t["score"])
        for t in obj_tags[:4]
    ]

    # 具体的な容器・素材タグがあれば上位2つを繋げた文字列をコンテキストに、なければ汎用ワード("packaging"、"包装")を使う
    if specific_ctx:
        ctx_en = " ".join(p[0] for p in specific_ctx[:2])
        ctx_ja = " ".join(p[1] for p in specific_ctx[:2])
    else:
        ctx_en, ctx_ja = "packaging", "包装"

    # 検索クエリ一覧
    trials = []
    # 「物体・中身タグ ＋ 包装コンテキスト」の組み合わせ
    for en, ja, sc in obj_pairs:
        trials.append((f"{en} {ctx_en}", f"{ja} {ctx_ja}", sc))
    # 具体的な容器・素材タグ単体のみ試し、スコアは最低0.70とする（抽象的なタグは除外する）
    for en, ja, sc in specific_ctx[:3]:
        trials.append((en, ja, max(sc, 0.70)))
    # 具体的な容器、素材タグが2つ以上ある場合は合体させたパターンも追加
    if len(specific_ctx) >= 2:
        trials.append((ctx_en, ctx_ja, max(float(np.mean([p[2] for p in specific_ctx[:2]])), 0.70)))
    # 物体タグも具体的容器タグも全くないときだけ、元の包装タグ単体にフォールバック
    if not trials and ctx_pairs:
        for en, ja, sc in ctx_pairs[:2]:
            trials.append((en, ja, max(sc, 0.70)))

    scored = {}
    for q_en, q_ja, v_sc in trials:
        # クエリを1つずつ取り出し、包装の品目(江東区CSVから抽出済み)と英語、日本語それぞれから類似度を計算
        vec_en = model.encode([q_en], normalize_embeddings=True)
        vec_ja = model.encode([q_ja], normalize_embeddings=True)
        sim_en = np.dot(pkg_embeddings, vec_en.T).squeeze()
        sim_ja = np.dot(pkg_embeddings, vec_ja.T).squeeze()
        blended_sim = (sim_en + sim_ja) / 2.0

        # クエリでの上位k件(3件)について一時的な総合点(rank_sc)を計算
        for idx in np.argsort(blended_sim)[::-1][:top_k]:
            sim_val = round(float(blended_sim[idx]), 4)
            # スコア0.53前後の包装タグでも類似度が高ければ上位に残るよう、緩やかな重み付けにする
            rank_sc = round(sim_val * (0.5 + 0.5 * min(v_sc, 0.90)), 4)
            item_name = pkg_items[idx]["品目"]
            # 高い方の結果で上書きして1件を絞る
            if item_name not in scored or rank_sc > scored[item_name]["rank_sc"]:
                scored[item_name] = {
                    "rank_sc": rank_sc,
                    "item": item_name,
                    "category": pkg_items[idx]["分別区分"],
                    "memo": pkg_items[idx]["備考"],
                    "alert": extract_parts_alerts(pkg_items[idx]["備考"]),
                    "similarity": sim_val,
                    "selection_type": "packaging",
                }
    # スコア(scored)を一時的な総合点数(rank_sc)が高い順番に並べる
    ranked = sorted(scored.values(), key=lambda x: x["rank_sc"], reverse=True)
    # 上位k件(3件)から、類似度0.55以上、一時的な総合点数(rank_scキー)を除いた候補リストを返す
    return [
        {k: v for k, v in cand.items() if k != "rank_sc"}
        for cand in ranked[:top_k]
        if cand["similarity"] >= 0.55
    ]
# 江東区DBの備考欄に書かれた注意事項を警告メッセージとして表示させる関数
def extract_parts_alerts(memo):
    # 備考欄が空欄、または文字列でない場合は「-」を返す
    if not memo or not isinstance(memo, str):
        return "-"
    # 備考欄に書かれた注意事項をチェックし、該当するものがあれば警告メッセージを作る
    alerts = []
    if "キャップ" in memo or "ラベル" in memo: alerts.append("⚠️ キャップとラベルを外す")
    if "汚れ" in memo or "すす" in memo or "洗っ" in memo: alerts.append("⚠️ 汚れを落とす（すすぐ）")
    if "電池" in memo: alerts.append("⚠️ 電池を抜く")
    if "中身" in memo or "空に" in memo: alerts.append("⚠️ 中身を使い切る")
    if "30cm" in memo: alerts.append("⚠️ 30cm以上は粗大ごみ")
    # 注意文が1つでもあれば"/"で繋いで返す、なければ「特になし」を返す
    return " / ".join(alerts) if alerts else "特になし"

# JANコードでYahoo!ショッピングAPIで上位5件検索し、多数決でブランドを選ぶ
def lookup_jan_yahoo(jan_code: str):
    # Yahoo!ショッピングAPIのIDが空の場合
    if not YAHOO_CLIENT_ID:
        raise Exception("YAHOO_CLIENT_ID が .env に設定されていません")
    # Yahoo!商品検索WebAPIの接続先URL
    url = "https://shopping.yahooapis.jp/ShoppingWebService/V3/itemSearch"
    # URLの後ろにつける検索条件
    params = {
        "appid": YAHOO_CLIENT_ID, # APIキー
        "jan_code": jan_code, # 検索したいバーコード番号
        "results": 5,  # 上位5件を取得
    }
    # Yahoo!に条件に沿ったリクエスト送信
    res = requests.get(url, params=params, timeout=10)
    # 400、500番台のエラーの場合、処理を止める
    res.raise_for_status()
    # 返ってきたJSONテキストをPythonの辞書データに変換する
    data = res.json()

    # 検索結果の商品一覧が0件ならNoneとする
    hits = data.get("hits", [])
    if not hits:
        return None

    # 上位5件から空欄を除いたブランド名を集めて最頻値を取る
    brands = [
        (h.get("brand") or {}).get("name", "").strip()
        for h in hits
        # 空欄やブランド登録なしなどを除外する
        if (h.get("brand") or {}).get("name", "").strip() not in INVALID_BRANDS
    ]
    # 最頻ブランドがあればそのブランド名を取り出し、なければ"-"を返す
    brand_name = Counter(brands).most_common(1)[0][0] if brands else "-"
    # 最頻ブランドが見つからなくても、確認用の商品名を上位1件から取り出す
    product_name = hits[0].get("name", "")
    # 最頻ブランドと確認用の商品名を1つの辞書にまとめて返す
    return {
        "brand": brand_name,
        "product_name": product_name,
    }
# FlutterからJANコードを受け取る窓口
@app.post("/classify_barcode")
async def classify_barcode(req: BarcodeRequest):
    # 受け取ったバーコードの前後の空白を消して取得
    jan = req.jan_code.strip()
    # 数字以外が入っていたらエラー用JSONを返して終了
    if not jan.isdigit():
        return {
            "status": "エラー",
            "jan_code": jan,
            "brand": "-",
            "product_name": "-",
            "message": "バーコードの形式が正しくありません",
        }
    # キャッシュから以下の取り出し、切り出しを行う
    cache = state["barcode_cache"]
    # 13桁JANコード辞書(取り出し)
    jan_map = cache.get("jan", {})
    # 頭7桁の企業コード辞書(取り出し)
    gs1_map = cache.get("gs1", {})
    # 読み込まれたコード頭7桁(切り出し)
    gs1_prefix = jan[:7] if len(jan) >= 7 else ""

    # すでにユーザーが確定済みのJANコードならキャッシュから即返却
    if jan in jan_map:
        saved = jan_map[jan]
        # 過去に確定済みのデータがあるため、Yahoo!APIを呼ばずにキャッシュから即返却する
        return {
            "status": "キャッシュ一致（確定済）",
            "jan_code": jan,
            "brand": saved["brand"],
            "product_name": saved["product_name"],
        }

    # Yahoo! APIで検索
    try:
        product = lookup_jan_yahoo(jan)
    except Exception as e: # APIエラーが起きた場合
        return {
            "status": "APIエラー",
            "jan_code": jan,
            "brand": "-",
            "product_name": "-",
            "message": f"商品検索に失敗しました: {e}",
        }

    if not product:
        # 商品が見つからなくてもGS1頭7桁がキャッシュにあればブランドは補完、商品未登録で返す
        fallback_brand = gs1_map.get(gs1_prefix, "-")
        return {
            "status": "商品未登録",
            "jan_code": jan,
            "brand": fallback_brand,
            "product_name": "該当商品なし",
        }

    # APIでブランドが空欄でも、GS1頭7桁キャッシュにあればブランド名だけ入れる
    brand_name = product["brand"] if product["brand"] != "-" else gs1_map.get(gs1_prefix, "-")
    # 取得した企業・ブランド名と確認用の商品名をJSON形式でFlutterで返す
    return {
        "status": "バーコード一致",
        "jan_code": jan,
        "brand": brand_name,
        "product_name": product["product_name"],
    }

# ユーザーが企業名をあっていると確認したあとにキャッシュへ保存
@app.post("/confirm_barcode")
async def confirm_barcode(req: BarcodeConfirmRequest):
    jan = req.jan_code.strip()
    cache = state["barcode_cache"]
    cache.setdefault("jan", {}) # 辞書にJANコード保存用の枠がまだ無い場合に空辞書を作成
    cache.setdefault("gs1", {}) # 辞書にGS1保存用の枠がない場合に空辞書を作成

    # JANコードごとの確定情報を保存
    cache["jan"][jan] = {
        "brand": req.brand,
        "product_name": req.product_name,
    }

    # 45/49始まりかつブランド名があれば、GS1頭7桁とブランド名ペアも保存
    if jan.startswith(("45", "49")) and len(jan) >= 7 and req.brand not in ("", "-", "ブランド登録なし", "ノーブランド"):
        cache["gs1"][jan[:7]] = req.brand

    # メモリ上の最新キャッシュをbarcode_cache.jsonに書き出して保存
    save_json(BARCODE_CACHE_JSON, cache)
    return {"status": "saved", "jan_code": jan, "brand": req.brand}

#　Flutterからの画像を受け取り窓口
@app.post("/classify")
async def classify_garbage(file: UploadFile = File(...)):
    # 送られてきた画像の中身を読み込む
    content = await file.read()

    # 画像を永続保存するファイル名を初期化
    image_filename = ""
    # Vision APIに投げる前に画像を保存する
    try:
        # 画像保存用のフォルダを作成(ある場合は何もしない)
        COLLECTED_IMAGES_DIR.mkdir(exist_ok=True)
        suffix = Path(file.filename or "upload.jpg").suffix.lower()
        # jpg/jpeg/png/webp以外の拡張子はjpgに変換して保存する
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
            suffix = ".jpg"
        # ファイル名が被らないように、日付時刻＋ランダム6桁のUUIDを付与して保存する
        image_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}{suffix}"
        (COLLECTED_IMAGES_DIR / image_filename).write_bytes(content)
    except Exception:
        image_filename = ""

    # 読み込んだ画像をVision APIに投げ、タグ、ロゴ一覧、読み取ったテキストを受け取る
    labels, logos, ocr_text = detect_labels_vision_bytes(content)
    print("▼ Vision API 生タグ:", labels)

    # テキスト読み取りで会社名が取れれば優先し、なければロゴ検出の結果を使う
    ocr_company = extract_company_from_text(ocr_text)
    if ocr_company != "-":
        brand_str = ocr_company
        brand_method = "ocr"
    elif logos:
        brand_str = " ".join(logos)
        brand_method = "logo"
    else:
        brand_str = "-"
        brand_method = "none"

    # タグが1つも取れなければ特定不能と返す
    if not labels:
        return {
            "status": "特定不能（足切り）", "category": "不明", "item": "不明", "material": "不明",
            "brand": brand_str, "brand_method": brand_method, "alert": "-", "memo": "-", "alternatives": [],
            "has_packaging": False, "packaging_candidates": [], "image_file": image_filename, "score": 0.0
        }
    # 未知のタグは翻訳、必要なものは共有ボックス(state)から取り出す
    translate_missing_tags(labels)
    model = state["model"]
    ng_embeddings = state["ng_embeddings"]
    packaging_embeddings = state["packaging_embeddings"]
    packaging_context_embeddings = state["packaging_context_embeddings"]
    exclude_words = state["exclude_words"]
    trans_cache = state["trans_cache"]
    # 本命タグ・素材タグ・包装コンテキストタグのリスト・包装検出フラグ
    specific_tags, material_tags, packaging_ctx_tags = [], [], []
    has_packaging = False
    logo_set = {lg.lower().strip() for lg in logos}
    # 0.45以上で包装フラグと包装タグを記録、0.55未満、除外ワード、ロゴ名、NG概念を除外した上で素材と本命タグを振り分ける
    for lb in labels:
        desc_lower = lb["description"].lower().strip()
        # 自信度0.45未満、除外ワードは弾く
        if lb["score"] < 0.45 or desc_lower in exclude_words:
            continue
        # 1回だけベクトル化し、包装検出（0.45以上）とNG概念判定（0.55以上）の両方に使う
        tag_vec = model.encode([desc_lower], normalize_embeddings=True)
        # 包装系タグはスコア0.45〜0.53前後で出やすいため、0.55足切り前に「包装が写っているか」だけ汎用ベクトルで記録する
        if float(np.max(np.dot(packaging_embeddings, tag_vec.T))) >= 0.68:
            has_packaging = True
        # パッケージ再検索で使うコンテキストタグ（包装・箱・袋・ボトル・素材など）を自動判定して記録する
        if float(np.max(np.dot(packaging_context_embeddings, tag_vec.T))) >= 0.68 or (
            desc_lower in MATERIAL_LABELS and lb["score"] >= 0.55
        ):
            packaging_ctx_tags.append(lb)
        # 自信度0.55未満は除外する
        if lb["score"] < 0.55:
            continue
        # 素材タグに振り分けて品目検索から外す
        if desc_lower in MATERIAL_LABELS:
            material_tags.append(lb)
            continue
        # ロゴ検出で取れたブランド名・企業名がweb検出(WEB_DETECTION)のタグに混ざった場合は品目検索から外す
        if desc_lower in logo_set:
            continue
        # NG概念に近いタグは品目検索から外す
        if float(np.max(np.dot(ng_embeddings, tag_vec.T))) >= 0.58:
            continue
        # これらの条件をクリアしたタグだけを品目検索用のタグとしてspecific_tagsに追加する
        specific_tags.append(lb)

    # すでに取れているVisionタグを使って、江東区CSVの包装・容器サブセットに絞って再検索する
    packaging_candidates = (
        search_koto_packaging_subset(packaging_ctx_tags, specific_tags, top_k=3)
        if (specific_tags or packaging_ctx_tags)
        else []
    )

    print(
        "▼ 判定シグナル:",
        f"has_packaging={has_packaging}",
        f"specific={[t['description'] for t in specific_tags]}",
        f"packaging_top={[c['item'] for c in packaging_candidates]}",
        f"brand={brand_str}",
    )

    # 素材タグを日本語に変換、順番を保ったまま重複を消してリスト化し、"/"で繋いだ文字列にする
    detected_materials = list(dict.fromkeys(
        MATERIAL_LABELS[m["description"].lower().strip()] for m in material_tags
    ))
    mat_str = " / ".join(detected_materials) if detected_materials else "不明"

    # タグの上位6つについての英語、日本語、スコアのペアを作る / 上位3つをスペースで繋げたパターン(スコアは平均を取る)も追加し、検索する
    best_candidate = None
    # 本命タグがあれば上位6件を一個ずつ検索リストに入れる
    if specific_tags:
        top_n = specific_tags[:6]
        trials = [(t["description"], trans_cache.get(t["description"], t["description"]), t["score"]) for t in top_n]
        # 上位3件を繋げたパターン(複合クエリ)も追加する
        if len(top_n[:3]) > 1:
            comb_en = " ".join(t["description"] for t in top_n[:3])
            comb_ja = " ".join(trans_cache.get(t["description"], t["description"]) for t in top_n[:3])
            trials.append((comb_en, comb_ja, round(float(np.mean([t["score"] for t in top_n[:3]])), 4)))
        # 上位タグ6つ+上位3件を繋げた複合クエリ1つの合計7つのタグを1つずつ検索にかけ、Visionスコア x 1位の類似度の総合スコアが高かった結果を保存する
        for q_en, q_ja, v_sc in trials:
            m_list = search_koto_rules_hybrid(q_en, q_ja, top_k=3)
            comb_sc = round(v_sc * m_list[0]["similarity"], 4)
            if best_candidate is None or comb_sc > best_candidate["combined"]:
                best_candidate = {"v_score": v_sc, "matches": m_list, "sim": m_list[0]["similarity"], "combined": comb_sc}
    # 品目タグより素材タグの自信度が0.15高ければ素材優先フラグにするが、類似度0.88以上かつ総合スコア0.50以上ならば素材優先フラグを強制的にオフにする
    prefer_material = bool(material_tags and best_candidate and (material_tags[0]["score"] - best_candidate["v_score"] >= 0.15))
    special_match = bool(best_candidate and best_candidate["sim"] >= 0.88 and best_candidate["combined"] >= 0.50)
    # 特例条件(0.88以上かつ総合点0.50以上)に該当する場合は素材優先フラグをオフにする
    if special_match:
        prefer_material = False

    # Flutterに結果を返す
    # 条件クリアもしくは特例なら、1位の結果と2〜3位のリストをJSONに返す
    if best_candidate and not prefer_material and ((best_candidate["sim"] >= 0.75 and best_candidate["combined"] >= 0.65) or special_match):
        best = best_candidate["matches"][0]
        return {
            "status": "確定（マッチ）", "category": best["category"], "item": best["item"],
            "material": mat_str, "brand": brand_str, "brand_method": brand_method, "alert": extract_parts_alerts(best["memo"]),
            "memo": best["memo"], "alternatives": best_candidate["matches"][1:],
            "has_packaging": has_packaging, "packaging_candidates": packaging_candidates,
            "image_file": image_filename, "score": best_candidate["combined"]
        }
    # 素材タグがある場合、素材名と参考候補をJSONに返す
    if material_tags:
        return {
            "status": "素材から選択", "category": "各素材の分別を確認", "item": detected_materials[0],
            "material": mat_str, "brand": brand_str, "brand_method": brand_method, "alert": "素材別の分解ルールを確認",
            "memo": "-", "alternatives": best_candidate["matches"] if best_candidate else [],
            "has_packaging": has_packaging, "packaging_candidates": packaging_candidates,
            "image_file": image_filename, "score": 0.0
        }
    # 確定にもならず、素材タグもなかったが、江東区DBとの類似度が0.55以上ある場合、1位〜3位を候補としてJSONに返す
    if best_candidate and best_candidate["sim"] >= 0.55:
        best = best_candidate["matches"][0]
        return {
            "status": "候補から選択", "category": best["category"], "item": best["item"],
            "material": mat_str, "brand": brand_str, "brand_method": brand_method, "alert": extract_parts_alerts(best["memo"]),
            "memo": best["memo"], "alternatives": best_candidate["matches"][1:],
            "has_packaging": has_packaging, "packaging_candidates": packaging_candidates,
            "image_file": image_filename, "score": best_candidate["combined"]
        }
    # 本体候補が取れなくても包装タグが検出されていれば、パッケージ選択へ進める
    if has_packaging and packaging_candidates:
        return {
            "status": "パッケージ候補から選択", "category": "不明", "item": "不明",
            "material": mat_str, "brand": brand_str, "brand_method": brand_method, "alert": "-",
            "memo": "-", "alternatives": [],
            "has_packaging": True, "packaging_candidates": packaging_candidates,
            "image_file": image_filename, "score": 0.0
        }
    # 全て該当しない場合は特定不能とJSONに返す
    return {
        "status": "特定不能（足切り）", "category": "不明", "item": "不明", "material": mat_str,
        "brand": brand_str, "brand_method": brand_method, "alert": "-", "memo": "-", "alternatives": [],
        "has_packaging": False, "packaging_candidates": [], "image_file": image_filename, "score": 0.0
    }

# 品目のテキスト検索窓口
@app.post("/search_text")
async def search_text(req: TextSearchRequest):
    # 入力文字の前後の空白を消す
    q = req.query.strip()
    # 入力文字が空欄なら検索結果無しを返し、終了するチェック
    if not q:
        return {"status": "検索結果なし", "query": "", "candidates": []}

    q_lower = q.lower()
    koto_items = state["koto_items"]
    koto_embeddings = state["koto_embeddings"]
    model = state["model"]

    # 部分一致検索、先頭一致検索、完全一致検索の3つのリストに分ける
    exact_hits, prefix_hits, partial_hits = [], [], []
    seen_items = set()
    # 江東区CSVの品目を1件ずつ検索し、完全一致・先頭一致・部分一致の3つのリストに分ける
    for item in koto_items:
        name = item["品目"]
        name_lower = name.lower()
        # 完全一致・先頭一致・部分一致のいずれにも該当しない場合はスキップする
        if q_lower not in name_lower:
            continue
        # 文字検索でヒットした品目をFlutter用の1件の候補として辞書にまとめる
        entry = {
            "item": name, # 品目名
            "category": item["分別区分"], # 分別区分
            "memo": item["備考"], # 備考
            "alert": extract_parts_alerts(item["備考"]), # 備考欄から注意事項を抽出して警告メッセージ化
            "match_type": "partial", # 部分一致検索でヒットしたことを示す
            "similarity": 1.0, # 部分一致検索では類似度は1.0とする
        }
        # 完全一致した場合
        if name_lower == q_lower:
            exact_hits.append(entry)
        # 先頭一致した場合
        elif name_lower.startswith(q_lower):
            prefix_hits.append(entry)
        # 部分一致した場合
        else:
            partial_hits.append(entry)

    # 完全一致・先頭一致・部分一致の順に結合し、上位20件をまとめ、後で重複しないように記録する
    partial_results = (exact_hits + prefix_hits + partial_hits)[:20]
    for r in partial_results:
        seen_items.add(r["item"])

    # 入力文字をベクトル化
    q_vec = model.encode([q], normalize_embeddings=True)
    # 江東区CSVの品目ベクトルと入力文字ベクトルの内積を計算し、類似度を求める
    sims = np.dot(koto_embeddings, q_vec.T).squeeze()
    # 入力文字が3文字以上の場合は、連続する3文字の切れ端を作る
    q3 = {q_lower[i:i + 3] for i in range(len(q_lower) - 2)} if len(q_lower) >= 3 else set()
    scored_supplement = []
    # 類似度が0.55以上、または3文字以上共通＋最低限の意味関連性(0.45以上)があるものを残す
    for idx, item in enumerate(koto_items):
        name = item["品目"]
        # すでに出た品目名は飛ばす
        if name in seen_items:
            continue
        sim_val = round(float(sims[idx]), 4)
        name_lower = name.lower()
        # 3文字の切れ目が1つでも品目名に含まれるか判定
        has_3gram = any(gram in name_lower for gram in q3) if q3 else False
        # 意味類似度0.55以上、または3文字以上共通＋最低限の意味関連性(0.45以上)があるものを残す
        if sim_val < 0.55 and not (has_3gram and sim_val >= 0.45):
            continue
        # 3文字共通なら類似度に0.25を加算するスコアリングを行う
        blend_score = sim_val + (0.25 if has_3gram else 0.0)
        scored_supplement.append((blend_score, sim_val, idx))

    # スコアの高い順に並べる
    scored_supplement.sort(reverse=True)
    vector_results = []
    # 上位10件をFlutter用の候補リストに追加する
    for _, sim_val, idx in scored_supplement[:10]:
        name = koto_items[idx]["品目"]
        seen_items.add(name)
        # Flutter用の1件の候補として辞書にまとめる
        vector_results.append({
            "item": name, # 品目名
            "category": koto_items[idx]["分別区分"], # 分別区分
            "memo": koto_items[idx]["備考"], # 備考
            "alert": extract_parts_alerts(koto_items[idx]["備考"]), # 備考欄から注意事項を抽出して警告メッセージ化
            "match_type": "vector", # ベクトル類似度検索でヒットしたことを示す
            "similarity": sim_val, # 類似度
        })
    # 文字一致とベクトル類似度検索の結果を結合し、Flutterに返す
    candidates = partial_results + vector_results
    return {"status": "テキスト検索", "query": q, "candidates": candidates}


# パッケージ裏側の文字だけを再撮影して企業名を読み取る窓口
@app.post("/ocr_company")
async def ocr_company(file: UploadFile = File(...)):
    # 送られてきた画像の中身を読み込む
    content = await file.read()
    # Google Cloud Vision APIの窓口を用意
    client = vision.ImageAnnotatorClient()
    # 画像をVision APIに投げる準備
    image = vision.Image(content=content)
    # 文字認識の注文、最大1件の結果を返すように指定
    features = [vision.Feature(type_=vision.Feature.Type.TEXT_DETECTION, max_results=1)]
    # Vision APIに画像を投げて文字読み取り結果を取得
    response = client.annotate_image(request=vision.AnnotateImageRequest(image=image, features=features))
    # Vision APIでエラーが返ってきた場合は例外を投げる
    if response.error.message:
        raise Exception(f"Vision API Error: {response.error.message}")

    # 文字読み取りで抽出したテキスト全て取得
    ocr_text = response.text_annotations[0].description if response.text_annotations else ""
    # 読み取ったテキストから企業名を抽出する
    companies = extract_companies_from_text(ocr_text)
    return {
        "status": "OCR一致" if companies else "未検出", # 文字読み取り検索の結果
        "brand": companies[0] if companies else "-", # 企業名
        "candidates": companies, # 候補リスト
    }


# 企業・ブランド名を文字検索するときに呼ばれる窓口
@app.post("/search_company")
async def search_company(req: CompanySearchRequest):
    # ユーザーが入力した企業・ブランド名の前後の空白を消す
    q = req.query.strip()
    # 入力文字が空欄なら検索結果無しを返し、終了するチェック
    if not q:
        return {"status": "検索結果なし", "query": "", "candidates": [], "api_error": ""}

    q_lower = q.lower()
    # 最終的にFlutterに返す候補リスト
    candidates = []
    # 重複を防ぐために覚えておくセット
    seen_names = set()
    # 住所未保存の古いgBizキャッシュがあれば後から補完するための辞書
    gbiz_cache_indices = {}

    # アプリ内キャッシュ
    company_cache = state["company_cache"]
    barcode_cache = state["barcode_cache"]

    # キャッシュの企業・ブランド名の抽出方法を正規化する関数
    def normalize_origin(info_dict):
        raw_origin = str(info_dict.get("origin") or info_dict.get("source") or "").strip()
        if raw_origin in {"gbiz", "cache_gbiz"}:
            return "gbiz"
        if raw_origin in {"yahoo_brand", "cache_yahoo_brand", "barcode", "logo"}:
            return "yahoo_brand"
        return "user"

    cache_entries = {}
    # 企業検索キャッシュを読み込み、昔のバージョンでの仮の説明文が残っていたら空文字に置き換える
    for name, info in company_cache.items():
        if isinstance(info, dict):
            origin = normalize_origin(info)
            loc = str(info.get("location") or "").strip()
            if loc in {"アプリ内キャッシュ", "ユーザーから最近調べられています", "Yahoo!ショッピング（ブランド）"}:
                loc = ""
            cache_entries[name] = {
                "count": int(info.get("count", 1)),
                "corporate_number": str(info.get("corporate_number", "")),
                "origin": origin,
                "location": loc,
            }
    # バーコードの頭7桁キャッシュにあるブランド名も合流
    for name in (barcode_cache.get("gs1") or {}).values():
        if name and name not in INVALID_BRANDS:
            cache_entries.setdefault(name, {"count": 1, "corporate_number": "", "origin": "yahoo_brand", "location": ""})
    # 13桁のJANコードキャッシュのブランド名も合流
    for saved in (barcode_cache.get("jan") or {}).values():
        b_name = saved.get("brand", "") if isinstance(saved, dict) else ""
        if b_name and b_name not in INVALID_BRANDS:
            cache_entries.setdefault(b_name, {"count": 1, "corporate_number": "", "origin": "yahoo_brand", "location": ""})

    matched_cache = []
    # 入力文字を含むものだけ抽出
    for name, meta in cache_entries.items():
        name_lower = name.lower()
        if q_lower in name_lower:
            # 完全一致、先頭一致、部分一致の順にランク付けする
            rank_tier = 0 if name_lower == q_lower else (1 if name_lower.startswith(q_lower) else 2)
            # 一致の強さ、よく調べられてる順、社名が短い順でサジェストをソート用の組みを作ってリストに入れる
            matched_cache.append((
                rank_tier, -meta["count"], len(name),
                name, meta["corporate_number"], meta["origin"], meta["location"]
            ))
    # ソートする
    matched_cache.sort()
    gbiz_count = 0
    # 上位10件をFlutter用の候補リストに追加する
    for _, _, _, name, corp_num, origin, loc in matched_cache[:10]:
        seen_names.add(name)
        # gbizからヒットした場合は法人候補として追加し、住所が空なら後で補完するためにインデックスを記録しておく
        if origin == "gbiz":
            gbiz_count += 1
            if not loc:
                gbiz_cache_indices[name] = len(candidates)
            candidates.append({
                "name": name,
                "corporate_number": corp_num,
                "location": loc,
                "source": "cache_gbiz",
                "display_type": "company",
            })
        # Yahoo!ショッピングWebAPIからの場合はブランド候補として追加する
        elif origin == "yahoo_brand":
            candidates.append({
                "name": name,
                "corporate_number": "",
                "location": "",
                "source": "cache_yahoo_brand",
                "display_type": "brand",
            })
        # ユーザーが過去に検索したキャッシュの場合はユーザー候補として追加する
        else:
            candidates.append({
                "name": name,
                "corporate_number": "",
                "location": "ユーザーから最近調べられています",
                "source": "cache_user",
                "display_type": "user",
            })

    # gBizINFO APIで全国の正式な法人名を検索して補完
    api_error = ""
    # トークンがあるときに実行する
    if GBIZ_API_TOKEN:
        # ヘッダーAPIトークンを入れてgBizINFOから最大20件の法人情報を取得する
        try:
            res = requests.get(
                "https://api.info.gbiz.go.jp/hojin/v2/hojin",
                headers={
                    "X-hojinInfo-api-token": GBIZ_API_TOKEN,
                    "Accept": "application/json",
                },
                params={"name": q, "limit": 20, "page": 1},
                timeout=10,
            )
            res.raise_for_status()
            data = res.json()
            gbiz_hits = []
            cache_updated = False
            # 法人名・法人番号・住所を取り出す
            for h in data.get("hojin-infos") or []:
                c_name = (h.get("name") or "").strip()
                if not c_name:
                    continue
                corp_num = str(h.get("corporate_number") or "")
                loc = str(h.get("location") or "")
                # 住所が未保存だった古いgBizキャッシュがヒットしたら住所・法人番号を自動補完する
                if c_name in gbiz_cache_indices:
                    idx = gbiz_cache_indices[c_name]
                    if loc:
                        candidates[idx]["location"] = loc
                    if corp_num:
                        candidates[idx]["corporate_number"] = corp_num
                    if c_name in company_cache and isinstance(company_cache[c_name], dict):
                        if loc:
                            company_cache[c_name]["location"] = loc
                        if corp_num:
                            company_cache[c_name]["corporate_number"] = corp_num
                        company_cache[c_name]["origin"] = "gbiz"
                        cache_updated = True
                    continue
                # すでにキャッシュで出た企業は重複のため飛ばす
                if c_name in seen_names:
                    continue
                c_lower = c_name.lower()
                rank_tier = 0 if c_lower == q_lower else (1 if c_lower.startswith(q_lower) else 2)
                # 新しい法人会社を並べ替え用の一時リストに追加
                gbiz_hits.append((rank_tier, len(c_name), c_name, corp_num, loc))
            # 古いキャッシュの住所を補完した場合だけJSONファイルを更新保存
            if cache_updated:
                save_json(COMPANY_CACHE_JSON, company_cache)

            # 一致度・短さ順に並べる
            gbiz_hits.sort()
            # 上位15件を企業名表示として返却用リストに入れる
            for _, _, c_name, corp_num, loc in gbiz_hits[:15]:
                seen_names.add(c_name)
                gbiz_count += 1
                candidates.append({
                    "name": c_name,
                    "corporate_number": corp_num,
                    "location": loc,
                    "source": "gbiz",
                    "display_type": "company",
                })
        except Exception as e: # 通信失敗やAPI障害が起きたときに、サーバーを止めずにエラー文を保存
            api_error = f"法人API検索に失敗しました: {e}"
    else: # トークンがない時のエラー文
        api_error = "GBIZ_API_TOKEN が .env に設定されていません"

    # 企業名（gBizINFO）で十分な候補が出ない(3件未満)場合はブランド名検索で補完
    if YAHOO_CLIENT_ID and gbiz_count < 3:
        try:
            # Yahoo!ショッピングWebAPIでブランド名を検索して補完(最大15件)
            y_res = requests.get(
                "https://shopping.yahooapis.jp/ShoppingWebService/V3/itemSearch",
                params={
                    "appid": YAHOO_CLIENT_ID,
                    "query": q,
                    "results": 15,
                },
                timeout=10,
            )
            # Yahoo!ショッピングWebAPIのエラーチェックと、返ってきたJSONを辞書に変換する処理
            y_res.raise_for_status()
            y_data = y_res.json()
            brand_counts = Counter()
            # Yahoo!でヒットした最大15商品から、有効なブランド名だけを取り出して登場回数を数えるループ処理
            for h in y_data.get("hits") or []:
                # ブランド名を取り出して前後の空白を消す
                b_name = ((h.get("brand") or {}).get("name") or "").strip()
                # ノーブランドやキャッシュから出なければ、ブランド名の登場回数に+1カウントする
                if b_name and b_name not in INVALID_BRANDS and b_name not in seen_names:
                    brand_counts[b_name] += 1

            yahoo_hits = []
            # 直前で集計したブランド名、15商品中何回出したかを1件ずつ取り出す
            for b_name, cnt in brand_counts.items():
                b_lower = b_name.lower()
                # 一致の強さ(rank_tier)を4段階で決める
                rank_tier = 0 if b_lower == q_lower else (1 if b_lower.startswith(q_lower) else (2 if q_lower in b_lower else 3))
                # 一致度・登場回数・短さ順に並べるためのリストを追加
                yahoo_hits.append((rank_tier, -cnt, len(b_name), b_name))
            # 一致度・登場回数・短さ順に並べる
            yahoo_hits.sort()
            # 上位10件をブランドから選択としてFlutter用の候補リストに追加する
            for _, _, _, b_name in yahoo_hits[:10]:
                seen_names.add(b_name)
                candidates.append({
                    "name": b_name, # ブランド名
                    "corporate_number": "", # 企業ナンバー
                    "location": "", # 住所
                    "source": "yahoo_brand", # 検索方法
                    "display_type": "brand", # ブランド候補
                })
        # すでにgBizINFO APIでエラーが出ていた場合は、Yahoo!APIのエラーは上書きせずに残す
        except Exception as e:
            if not api_error:
                api_error = f"ブランドAPI検索に失敗しました: {e}"
    # Flutterに返す
    return {
        "status": "検索完了", # 検索結果の状態
        "query": q, # 実際に検索した文字列
        "candidates": candidates, # キャッシュ→gBizINFO→Yahoo!ブランドの順に集めた候補一覧リスト
        "api_error": api_error, # APIで通信失敗・キー未設定が起きた時のエラー文
    }


# 利用経路・判定方法・企業名・不明理由・保存画像などを研究用CSVの記録、企業キャッシュへの学習を行う窓口
@app.post("/log_result")
async def log_result(req: ResearchLogRequest):
    # 研究用CSVの1行目に書く見出しリスト
    expected_header = [
        "timestamp", # タイムスタンプ
        "input_method", # 検索方法
        "item_method", # 品目の決め方
        "item", # 品目
        "category", # カテゴリー
        "brand", # 企業・ブランド名
        "brand_method", # 企業・ブランド名の抽出方法
        "unknown_reason", # 企業名が不明だった理由
        "jan_code", # JANコード
        "corporate_number", # 企業ナンバー
        "image_file", # 画像名
    ]
    # すでに研究用CSVが存在するかどうか確認
    file_exists = RESEARCH_LOGS_CSV.exists()

    # 過去のヘッダー（10列）CSVがある場合は、先頭行と既存行に image_file 列を安全に補完してから追記する
    if file_exists:
        with RESEARCH_LOGS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        if rows and "image_file" not in rows[0]:
            upgraded = [expected_header]
            for r in rows[1:]:
                upgraded.append(r + [""] * max(0, len(expected_header) - len(r)))
            with RESEARCH_LOGS_CSV.open("w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(upgraded)

    # 既存ファイルがあれば末尾追記モード、なければ新規作成モードを選ぶ
    mode = "a" if file_exists else "w"
    # 新規作成の時だけ先頭に文字化け対策(BOM)、追記時は"utf-8"にする
    encoding = "utf-8" if file_exists else "utf-8-sig"
    with RESEARCH_LOGS_CSV.open(mode, encoding=encoding, newline="") as f:
        writer = csv.writer(f)
        # 新規作成の時だけ1行目に見出しを書く
        if not file_exists:
            writer.writerow(expected_header)
        # 現在日時、Flutterからの10項目を追加する
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            req.input_method,
            req.item_method,
            req.item,
            req.category,
            req.brand,
            req.brand_method,
            req.unknown_reason,
            req.jan_code,
            req.corporate_number,
            req.image_file,
        ])

    # 有効な企業名が確定された場合は、元の取得元(origin)と住所(location)を保持したままアプリ内キャッシュに学習保存する
    clean_brand = req.brand.strip()
    # 有効な企業・ブランド名が確定した時だけ学習する
    if clean_brand not in INVALID_BRANDS and clean_brand != "不明":
        company_cache = state["company_cache"]
        entry = company_cache.get(clean_brand)
        # キャッシュ初登場なら、初期辞書を新規作成
        if not isinstance(entry, dict):
            # 回数、法人番号、取得元、住所
            entry = {"count": 0, "corporate_number": "", "origin": "user", "location": ""}

        existing_origin = str(entry.get("origin") or entry.get("source") or "")
        # 企業・ブランド名の取得元(origin)を決定
        if req.brand_method in {"gbiz", "cache_gbiz"}:
            origin = "gbiz"
        elif req.brand_method in {"yahoo_brand", "cache_yahoo_brand", "barcode", "logo"}:
            origin = "yahoo_brand"
        elif existing_origin in {"gbiz", "yahoo_brand"}:
            origin = existing_origin
        elif req.corporate_number:
            origin = "gbiz"
        else:
            origin = "user"

        # 検索回数を+1
        entry["count"] = int(entry.get("count", 0)) + 1
        # 法人番号があれば保存
        if req.corporate_number:
            entry["corporate_number"] = req.corporate_number
        # 住所の前後の空白を消す
        clean_loc = req.location.strip()
        # 住所が仮文言でなければ(本物の住所)保存
        if clean_loc and clean_loc not in {"アプリ内キャッシュ", "ユーザーから最近調べられています", "Yahoo!ショッピング（ブランド）"}:
            entry["location"] = clean_loc
        # 企業・ブランド名抽出方法
        entry["origin"] = origin
        # 昔のコードとの互換性のため、sourceにもoriginと同じ値を入れておく処理
        entry["source"] = origin
        # メモリ上の辞書を更新し、JSONファイルに書き出し
        company_cache[clean_brand] = entry
        save_json(COMPANY_CACHE_JSON, company_cache)
    # 記録完了をFlutterに返して終了！
    return {"status": "logged"}
