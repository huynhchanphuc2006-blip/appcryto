"""Trợ lý kế hoạch đầu tư tiền mã hoá (bản thử nghiệm).

Nguyên tắc: không tạo dữ liệu giả, không phát lệnh mua/bán.
Nguồn: CoinGecko (giá, vốn hóa, nguồn cung) và Binance (lịch sử giá ngày).
"""
import io
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

VN_TZ = timezone(timedelta(hours=7))
HEADERS = {"User-Agent": "crypto-plan-assistant/0.1"}
CG_URL = "https://api.coingecko.com/api/v3/coins/markets"
BINANCE_URL = "https://data-api.binance.vision/api/v3/klines"

# mã: (id CoinGecko, cặp Binance)
COINS = {
    "BTC": ("bitcoin", "BTCUSDT"),
    "ETH": ("ethereum", "ETHUSDT"),
    "BNB": ("binancecoin", "BNBUSDT"),
    "XRP": ("ripple", "XRPUSDT"),
    "SOL": ("solana", "SOLUSDT"),
    "TRX": ("tron", "TRXUSDT"),
    "DOGE": ("dogecoin", "DOGEUSDT"),
    "ADA": ("cardano", "ADAUSDT"),
    "LINK": ("chainlink", "LINKUSDT"),
    "ZEC": ("zcash", "ZECUSDT"),
}


# ---------- Dữ liệu ----------
@st.cache_data(ttl=120, show_spinner=False)
def fetch_market() -> tuple[pd.DataFrame, str]:
    """Giá và thông tin thị trường. Lỗi thì ném ngoại lệ (không được cache)."""
    ids = ",".join(cg for cg, _ in COINS.values())
    r = requests.get(CG_URL, params={"vs_currency": "usd", "ids": ids}, headers=HEADERS, timeout=10)
    r.raise_for_status()
    by_id = {x["id"]: x for x in r.json()}
    rows = {}
    for sym, (cg, _) in COINS.items():
        x = by_id.get(cg)
        if x and x.get("current_price"):
            rows[sym] = x
    if not rows:
        raise ValueError("CoinGecko không trả về giá")
    fetched = datetime.now(VN_TZ).strftime("%H:%M %d/%m/%Y")
    return pd.DataFrame.from_dict(rows, orient="index"), fetched


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_history(pair: str, days: int = 1825) -> pd.Series:
    """Giá đóng cửa theo ngày, chỉ lấy nến đã đóng."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = now_ms - days * 86_400_000
    rows = []
    while start < now_ms:
        r = requests.get(
            BINANCE_URL,
            params={"symbol": pair, "interval": "1d", "startTime": start, "limit": 1000},
            headers=HEADERS,
            timeout=10,
        )
        r.raise_for_status()
        batch = r.json()
        rows += batch
        if len(batch) < 1000:
            break
        start = batch[-1][0] + 86_400_000
    closed = [k for k in rows if k[6] < now_ms]
    if not closed:
        raise ValueError(f"Không có lịch sử giá cho {pair}")
    index = pd.to_datetime([k[0] for k in closed], unit="ms")
    return pd.Series([float(k[4]) for k in closed], index=index, name=pair)


# ---------- Tính toán ----------
def max_drawdown(values: pd.Series) -> float:
    """Mức giảm sâu nhất từ đỉnh, dạng số âm (-0.5 = giảm 50%)."""
    return float((values / values.cummax() - 1).min())


def simulate(prices: pd.Series, total: float, months: int, fee: float) -> pd.DataFrame:
    """Giá trị tài sản theo ngày: mua một lần so với chia đều hằng tháng.

    DCA tính cả tiền mặt chưa giải ngân để hai cách dùng cùng số vốn.
    """
    step = 30
    p = prices.iloc[-months * step:]
    lump = total * (1 - fee) / p.iloc[0] * p
    buys = pd.Series(0.0, index=p.index)
    buys.iloc[::step] = total / months
    units = (buys * (1 - fee) / p).cumsum()
    cash = total - buys.cumsum()
    return pd.DataFrame({"Mua một lần": lump, "Mua đều hằng tháng": units * p + cash})


def all_windows(prices: pd.Series, months: int, fee: float) -> pd.DataFrame:
    """Lãi/lỗ cuối kỳ (%) nếu bắt đầu ở từng thời điểm trong lịch sử (cách nhau 7 ngày)."""
    n = months * 30
    out = []
    for i in range(0, len(prices) - n + 1, 7):
        final = simulate(prices.iloc[i:i + n], 1.0, months, fee).iloc[-1]
        out.append((final - 1) * 100)
    return pd.DataFrame(out)


def portfolio_table(holdings: pd.DataFrame, prices: pd.Series, cash: float) -> tuple[pd.DataFrame, float]:
    d = holdings.copy().fillna(0)
    d["Giá"] = prices.reindex(d.index)
    d["Giá trị"] = d["Số lượng"] * d["Giá"]
    cost = d["Số lượng"] * d["Giá vốn"]
    d["Lãi/lỗ"] = np.where(d["Giá vốn"] > 0, d["Giá trị"] - cost, np.nan)
    total = float(d["Giá trị"].sum()) + cash
    d["Tỷ trọng %"] = d["Giá trị"] / total * 100 if total > 0 else 0.0
    d["Lệch so với kế hoạch"] = d["Tỷ trọng %"] - d["Mục tiêu %"]
    return d, total


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name)
    return buf.getvalue()


def usd(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


# ---------- Giao diện ----------
def main() -> None:
    st.set_page_config(page_title="Trợ lý kế hoạch crypto", page_icon="🧭", layout="wide")
    st.title("🧭 Trợ lý kế hoạch đầu tư crypto")
    st.caption("Dữ liệu để bạn tự quyết định. Không phải lời khuyên tài chính, không dự đoán giá.")

    saved = {}
    with st.sidebar:
        up = st.file_uploader("Mở kế hoạch đã lưu (.json)", type="json")
        if up:
            try:
                saved = json.loads(up.getvalue())
                if not isinstance(saved, dict):
                    raise ValueError
            except ValueError:
                st.error("File kế hoạch không hợp lệ.")
                saved = {}
        st.header("Hồ sơ của bạn")
        cash = st.number_input("Tiền mặt / stablecoin dành cho kế hoạch ($)", 0.0, value=float(saved.get("cash", 1000.0)), step=100.0)
        monthly = st.number_input("Góp thêm mỗi tháng ($)", 0.0, value=float(saved.get("monthly", 100.0)), step=50.0)
        years = st.slider("Thời gian đầu tư (năm)", 1, 10, int(saved.get("years", 3)))
        max_loss = st.slider("Mức lỗ tối đa chịu được (%)", 5, 90, int(saved.get("max_loss", 30)))
        band = st.slider("Cảnh báo khi tỷ trọng lệch quá (điểm %)", 1, 30, int(saved.get("band", 5)))
        if st.button("Cập nhật giá"):
            fetch_market.clear()

    try:
        market, fetched = fetch_market()
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Không lấy được dữ liệu thị trường. App không hiển thị số giả. Hãy thử lại sau ít phút.\n\nChi tiết: {e}")
        st.stop()
    prices = market["current_price"].astype(float)
    st.caption(f"Giá từ CoinGecko, lấy lúc {fetched} (giờ Việt Nam).")

    tab_port, tab_dca, tab_coin = st.tabs(["Danh mục và rủi ro", "Mua một lần hay DCA", "Hồ sơ đồng coin"])

    # --- Danh mục ---
    with tab_port:
        st.subheader("Nhập danh mục và tỷ trọng mục tiêu")
        st.caption("Giá vốn để 0 nếu không nhớ. Phần % không phân cho coin được tính là tiền mặt.")
        old = saved.get("holdings", {})
        default_target = {"BTC": 40.0, "ETH": 20.0}
        base = pd.DataFrame(
            [
                {
                    "Coin": s,
                    "Số lượng": float(old.get(s, {}).get("Số lượng", 0)),
                    "Giá vốn": float(old.get(s, {}).get("Giá vốn", 0)),
                    "Mục tiêu %": float(old.get(s, {}).get("Mục tiêu %", default_target.get(s, 0))),
                }
                for s in market.index
            ]
        ).set_index("Coin")
        holdings = st.data_editor(
            base,
            width="stretch",
            key=f"holdings_{up.file_id if up else 'new'}",
            column_config={c: st.column_config.NumberColumn(min_value=0.0, format="%.8g") for c in base.columns},
        ).fillna(0)

        table, total = portfolio_table(holdings, prices, cash)
        target_sum = float(holdings["Mục tiêu %"].sum())
        if target_sum > 100:
            st.error(f"Tổng tỷ trọng mục tiêu là {target_sum:.0f}%, vượt 100%. Hãy giảm bớt.")
            st.stop()

        invested = holdings["Giá vốn"].gt(0) & holdings["Số lượng"].gt(0)
        cost = float((holdings["Số lượng"] * holdings["Giá vốn"])[invested].sum())
        pnl = float(table.loc[invested, "Lãi/lỗ"].sum())
        a, b, c = st.columns(3)
        a.metric("Tổng tài sản", usd(total))
        b.metric("Lãi/lỗ (coin có giá vốn)", usd(pnl), f"{pnl / cost * 100:+.1f}%" if cost else None)
        c.metric("Tiền góp dự kiến thêm", usd(monthly * 12 * years), f"trong {years} năm", delta_color="off")

        st.subheader("Việc cần chú ý")
        notes = []
        if cost and pnl / cost * 100 <= -max_loss * 0.8:
            notes.append(f"Lỗ hiện tại {pnl / cost * 100:.1f}% đã gần hoặc vượt giới hạn {max_loss}% của bạn.")
        holding_any = holdings["Số lượng"].gt(0).any()
        if holding_any:
            for sym, row in table.iterrows():
                gap = row["Lệch so với kế hoạch"]
                if abs(gap) > band:
                    notes.append(f"{sym} đang {'cao' if gap > 0 else 'thấp'} hơn kế hoạch {abs(gap):.1f} điểm %.")
        worst_planned = target_sum * 0.7
        if worst_planned > max_loss:
            notes.append(
                f"Kế hoạch có {target_sum:.0f}% là coin. Nếu coin giảm 70%, bạn mất khoảng {worst_planned:.0f}%, "
                f"vượt mức {max_loss}% bạn chịu được. Tỷ trọng coin phù hợp với kịch bản này là tối đa {max_loss / 0.7:.0f}%."
            )
        for n in notes:
            st.warning(n)
        if not notes:
            st.success("Chưa có mục nào vượt ngưỡng bạn đặt.")
        if not holding_any:
            st.info("Nhập số lượng coin đang giữ để so với kế hoạch.")

        st.subheader("Nếu toàn bộ coin giảm giá")
        stress = pd.DataFrame(
            [
                {
                    "Kịch bản": f"Giảm {int(d * 100)}%",
                    "Danh mục hiện tại mất": usd(float(table["Giá trị"].sum()) * d),
                    "Kế hoạch mục tiêu mất": usd(total * target_sum / 100 * d),
                }
                for d in (0.3, 0.5, 0.7)
            ]
        )
        st.dataframe(stress, hide_index=True, width="stretch")
        st.dataframe(table.round(2), width="stretch")

        plan = {
            "cash": cash, "monthly": monthly, "years": years, "max_loss": max_loss, "band": band,
            "holdings": holdings.to_dict(orient="index"),
        }
        left, right = st.columns(2)
        left.download_button("Lưu kế hoạch (.json)", json.dumps(plan, ensure_ascii=False), "ke-hoach.json", "application/json")
        right.download_button(
            "Tải báo cáo Excel",
            to_excel({"Danh muc": table, "Kich ban": stress.set_index("Kịch bản")}),
            "bao-cao-danh-muc.xlsx",
        )

    # --- DCA ---
    with tab_dca:
        a, b, c, d = st.columns(4)
        sym = a.selectbox("Coin", list(market.index), key="dca_coin")
        amount = b.number_input("Tổng vốn mô phỏng ($)", 100.0, value=1200.0, step=100.0)
        months = c.selectbox("Số tháng", [6, 12, 24, 36], index=1)
        fee = d.number_input("Phí mỗi lần mua (%)", 0.0, 5.0, 0.1, 0.05) / 100
        try:
            history = fetch_history(COINS[sym][1])
        except (requests.RequestException, ValueError) as e:
            st.error(f"Không lấy được lịch sử giá: {e}")
        else:
            if len(history) < months * 30:
                st.warning("Lịch sử giá chưa đủ dài cho số tháng này.")
            else:
                sim = simulate(history, amount, months, fee)
                st.markdown(f"**{months} tháng gần nhất** (đến {history.index[-1]:%d/%m/%Y})")
                st.line_chart(sim)
                summary = pd.DataFrame({
                    "Giá trị cuối kỳ": sim.iloc[-1].map(usd),
                    "Lãi/lỗ %": ((sim.iloc[-1] / amount - 1) * 100).round(1),
                    "Sụt giảm sâu nhất %": [round(max_drawdown(sim[col]) * 100, 1) for col in sim],
                })
                st.dataframe(summary, width="stretch")

                windows = all_windows(history, months, fee)
                st.markdown(f"**Mọi giai đoạn {months} tháng trong dữ liệu** ({history.index[0]:%m/%Y} – {history.index[-1]:%m/%Y})")
                stats = pd.DataFrame({
                    "Xấu nhất %": windows.min(),
                    "Trung vị %": windows.median(),
                    "Tốt nhất %": windows.max(),
                    "Số giai đoạn bị lỗ %": (windows < 0).mean() * 100,
                }).round(1)
                st.dataframe(stats, width="stretch")
                st.caption("Các giai đoạn chồng lấn nhau. Kết quả quá khứ không bảo đảm cho tương lai.")

    # --- Hồ sơ coin ---
    with tab_coin:
        sym = st.selectbox("Coin", list(market.index), key="info_coin")
        x = market.loc[sym]
        a, b, c, d = st.columns(4)
        a.metric("Giá", f"${x['current_price']:,.6g}", f"{(x.get('price_change_percentage_24h') or 0):+.2f}% / 24h")
        b.metric("Vốn hóa", f"${(x.get('market_cap') or 0) / 1e9:,.1f} tỷ")
        c.metric("Khối lượng 24h", f"${(x.get('total_volume') or 0) / 1e9:,.2f} tỷ")
        d.metric("So với đỉnh lịch sử", f"{(x.get('ath_change_percentage') or 0):.1f}%")

        supply, cap = x.get("circulating_supply"), x.get("max_supply")
        if pd.notna(supply) and pd.notna(cap) and cap:
            st.write(f"Nguồn cung đang lưu hành: **{supply / cap * 100:.1f}%** của tối đa.")
        else:
            st.write("Nguồn cung tối đa: không giới hạn hoặc chưa có dữ liệu.")
        st.caption("Lịch mở khóa token chưa được tích hợp.")

        try:
            history = fetch_history(COINS[sym][1])
        except (requests.RequestException, ValueError) as e:
            st.error(f"Không lấy được lịch sử giá: {e}")
        else:
            st.line_chart(history.rename("Giá đóng cửa (USDT)"))
            year = history.iloc[-365:]
            a, b = st.columns(2)
            a.metric("Biến động năm hóa (1 năm)", f"{year.pct_change().std() * np.sqrt(365) * 100:.0f}%")
            b.metric("Giảm sâu nhất trong dữ liệu", f"{max_drawdown(history) * 100:.0f}%")


if __name__ == "__main__":
    main()
