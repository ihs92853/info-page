
# app.py
# ---------------------------
# Streamlit: Ad Copy Chatbot using Google Gemini API
# Features:
# - System prompt specialized for advertising copy generation
# - Model selection (default: gemini-2.0-flash)
# - Conversation history & session ID display
# - 429 retry logic (backoff)
# - Optional CSV logging + downloadable log
# - Reset conversation
# - Works with st.secrets["GEMINI_API_KEY"], with fallback UI for manual key input
# ---------------------------

import os
import io
import time
import uuid
import json
import pandas as pd
import streamlit as st

try:
    import google.generativeai as genai
except Exception as e:
    st.error("google-generativeai 패키지가 필요합니다. requirements.txt로 설치 후 다시 시도하세요.")
    st.stop()

st.set_page_config(page_title="Ad Copy Chatbot", page_icon="🖋️", layout="wide")

# ---------------------------
# Helpers
# ---------------------------
def get_api_key_from_env_or_ui() -> str:
    # Priority: st.secrets -> environment -> sidebar input
    key = None
    try:
        key = st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        key = None

    if not key:
        key = os.getenv("GEMINI_API_KEY")

    if not key:
        with st.sidebar:
            st.markdown("### API Key 입력")
            st.info("st.secrets에 키가 없다면 임시로 여기에 입력해 주세요. (앱 실행 중에만 사용)")
            key = st.text_input("GEMINI_API_KEY", type="password", help="Google AI Studio에서 발급")
    return key


def init_states():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "history" not in st.session_state:
        st.session_state.history = []  # list of dicts: {"role": "user"/"model", "content": "..."}
    if "log_rows" not in st.session_state:
        st.session_state.log_rows = []  # for CSV logging


def system_prompt():
    return (
        "당신은 세계 수준의 광고 카피라이터 겸 크리에이티브 디렉터입니다.\n"
        "목표: 사용자가 제공한 브랜드/제품/타깃/매체/톤&무드/핵심 베네핏을 반영하여, "
        "채널 별로 즉시 사용 가능한 카피를 다각도로 제안하세요.\n\n"
        "출력 규칙:\n"
        "1) 모든 결과는 사용자가 지정한 언어(ko 또는 en)로 작성합니다.\n"
        "2) 반드시 아래 섹션을 포함해 Markdown으로 구성합니다.\n"
        "   - **Headline (3~7개)**: 짧고 강렬, 14자 내외(ko 기준) 또는 5~8 words(en).\n"
        "   - **Body Copy (3안)**: 1~2문장, 핵심 베네핏과 차별점 포함.\n"
        "   - **CTA Options (3개)**: 행동 유도 문구.\n"
        "   - **Hashtags (5~8개)**: 채널/타깃에 맞춰 자연스럽게.\n"
        "   - **15s Script (1안)**: 숏폼/리일스용 시나리오 (장면 3~5컷, SFX/BGM/자막 제안 포함).\n"
        "3) 광고 심의에 문제가 될 수 있는 과장·비방 표현은 지양하고, 사실 기반 표현을 사용합니다.\n"
        "4) 만약 입력 정보가 불완전하면, 합리적 가정 하에 안전한 범위에서 창의적으로 보완합니다.\n"
        "5) 타깃/매체/톤에 따라 스타일을 유연하게 조정하되, 브랜드 일관성을 유지합니다.\n"
        "6) 필요 시 **A/B 테스트 포인트**(후킹 문구, 베네핏 표현, CTA 버전 등)를 끝에 3가지로 제안하세요.\n"
    )


def build_user_task(
    brand, product, benefit, target, tone, channel, constraints, language, variants
):
    # Normalize and build a concise JSON-like task for the model
    payload = {
        "brand": brand,
        "product_or_service": product,
        "key_benefit": benefit,
        "target_audience": target,
        "tone_style": tone,
        "primary_channel": channel,
        "constraints": constraints,
        "language": language,
        "variants": variants,
    }
    return (
        "다음 브리프를 바탕으로 광고 카피를 만들어 주세요.\n"
        f"브리프(JSON):\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "요청: 위 시스템 프롬프트의 출력 규칙을 따르되, "
        "선택한 채널에 특히 최적화된 문장 길이와 포맷을 사용하세요. "
        "또한 variants 수에 맞춰 **서로 다른 콘셉트**를 명확히 나누어 제시하세요 "
        "(예: Concept A/B/C...)."
    )


def call_gemini(model_name: str, api_key: str, sys_prompt: str, user_task: str, max_retries: int = 3) -> str:
    genai = __import__("google.generativeai", fromlist=["*"])
    genai.configure(api_key=api_key)

    # Prefer new Responses API if available, else fallback to text generation
    model = genai.GenerativeModel(model_name, system_instruction=sys_prompt)

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = model.generate_content(user_task)
            if hasattr(resp, "text") and resp.text:
                return resp.text
            # Some SDK versions return candidates
            if hasattr(resp, "candidates") and resp.candidates:
                parts = []
                for cand in resp.candidates:
                    if hasattr(cand, "content") and getattr(cand.content, "parts", None):
                        for p in cand.content.parts:
                            parts.append(getattr(p, "text", ""))
                txt = "\n".join([p for p in parts if p])
                if txt.strip():
                    return txt
            # Fallback
            return str(resp)
        except Exception as e:
            last_err = e
            # crude 429/backoff handling
            if "429" in str(e) or "ResourceExhausted" in str(e):
                sleep_s = 1.5 * attempt
                time.sleep(sleep_s)
                continue
            else:
                break
    raise RuntimeError(f"Gemini 호출 실패: {last_err}")


def append_history(role: str, content: str):
    st.session_state.history.append({"role": role, "content": content})


def render_history():
    with st.expander("대화 히스토리 보기", expanded=False):
        for turn in st.session_state.history[-12:]:
            if turn["role"] == "user":
                st.markdown(f"**🧑 사용자:** {turn['content']}")
            else:
                st.markdown(f"**🤖 모델:** {turn['content']}")


def log_to_csv(row: dict):
    st.session_state.log_rows.append(row)


def get_csv_bytes():
    if not st.session_state.log_rows:
        return None
    df = pd.DataFrame(st.session_state.log_rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False, encoding="utf-8")
    return buf.getvalue().encode("utf-8")


# ---------------------------
# UI – Sidebar
# ---------------------------
init_states()

with st.sidebar:
    st.title("🖋️ Ad Copy Chatbot")
    st.caption("Gemini 기반 광고 카피 자동 생성")
    api_key = get_api_key_from_env_or_ui()

    model_name = st.selectbox(
        "모델 선택",
        options=["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        index=0,
        help="가볍고 빠르게는 flash, 정교하게는 pro",
    )
    enable_log = st.toggle("CSV 로그 기록", value=False, help="입력/출력을 CSV로 기록해 다운로드")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("대화 초기화"):
            st.session_state.history = []
            st.toast("히스토리 초기화 완료", icon="🧹")
    with col_b:
        csv_bytes = get_csv_bytes()
        st.download_button(
            "로그 다운로드 (CSV)",
            data=csv_bytes if csv_bytes else b"",
            file_name=f"ad_copy_logs_{st.session_state.session_id}.csv",
            disabled=(csv_bytes is None),
            help="기록이 있을 때만 활성화",
        )

    st.markdown("---")
    st.markdown(f"**세션:** `{st.session_state.session_id}`")
    st.markdown(f"**모델:** `{model_name}`")

# ---------------------------
# UI – Main
# ---------------------------
st.header("광고 카피 챗봇")
st.write("브리프를 입력하고 카피를 생성하세요. 오른쪽 사이드바에서 모델/로그를 설정할 수 있어요.")

with st.form("brief_form"):
    col1, col2 = st.columns(2)
    with col1:
        brand = st.text_input("브랜드명", placeholder="예: Red Bull")
        product = st.text_input("제품/서비스", placeholder="예: 에너지 드링크 / 신규 구독 서비스")
        benefit = st.text_area("핵심 베네핏", placeholder="예: 지치지 않는 집중력, 강력한 에너지 부스트")
        target = st.text_input("타깃 오디언스", placeholder="예: 18-29 대학생·크리에이터·게이머")
    with col2:
        tone = st.text_input("톤 & 무드", placeholder="예: 대담하고 재치 있게, 위트 있는 직설 화법")
        channel = st.selectbox(
            "주요 매체",
            ["Instagram Reel", "TikTok", "YouTube Shorts", "OOH", "Display", "Search", "Landing Page", "Email"],
            index=0,
        )
        constraints = st.text_area("제약/필수 문구 (선택)", placeholder="예: 법적 문구, 금지어, 가격/기간 정보 등")
        language = st.selectbox("출력 언어", ["ko", "en"], index=0)
    variants = st.slider("콘셉트(Variants) 개수", min_value=1, max_value=5, value=3, step=1)

    submitted = st.form_submit_button("카피 생성")

if submitted:
    if not api_key:
        st.error("GEMINI_API_KEY가 필요합니다. 사이드바에서 입력하거나 st.secrets를 설정하세요.")
        st.stop()

    sysp = system_prompt()
    user_task = build_user_task(
        brand=brand.strip(),
        product=product.strip(),
        benefit=benefit.strip(),
        target=target.strip(),
        tone=tone.strip(),
        channel=channel,
        constraints=constraints.strip(),
        language=language,
        variants=variants,
    )

    append_history("user", user_task)

    with st.spinner("카피 생성 중..."):
        try:
            output = call_gemini(
                model_name=model_name,
                api_key=api_key,
                sys_prompt=sysp,
                user_task=user_task,
                max_retries=3,
            )
            append_history("model", output)
        except Exception as e:
            st.error(f"생성 중 오류가 발생했습니다: {e}")
            st.stop()

    st.success("생성 완료! 아래 결과를 확인하세요.")
    st.markdown("---")
    st.markdown(output)

    if enable_log:
        log_row = {
            "session_id": st.session_state.session_id,
            "model": model_name,
            "brand": brand,
            "product": product,
            "benefit": benefit,
            "target": target,
            "tone": tone,
            "channel": channel,
            "constraints": constraints,
            "language": language,
            "variants": variants,
            "output_markdown": output,
            "ts": int(time.time()),
        }
        log_to_csv(log_row)

render_history()

st.caption("Tip: 과장/비방 표현은 피하고, 채널 특성에 맞는 길이/형식으로 실전형 카피를 만드세요.")
