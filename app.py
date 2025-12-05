import streamlit as st
import yfinance as yf
import pandas as pd
import ta
import plotly.graph_objects as go
from openai import OpenAI
import streamlit.components.v1 as components

# -----------------------------------------------------------------------------
# 1. CONFIG & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Trifecta Alpha Terminal",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dark "Terminal" Aesthetic
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Metrics Styling */
    div[data-testid="stMetric"] {
        background-color: #1e2130;
        border: 1px solid #333;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #161924;
    }
    
    /* Button Styling */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        color: #0e1117;
        border: none;
        font-weight: bold;
        padding: 0.5rem 2rem;
        border-radius: 5px;
    }
    div.stButton > button:hover {
        opacity: 0.9;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #1e2130;
        border-radius: 5px;
        color: white;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #00C9FF;
        color: #000;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. CORE FUNCTIONS
# -----------------------------------------------------------------------------

def fetch_data(symbol):
    """
    Fetches 1 year of history, basic info, and news using YFinance.
    """
    try:
        ticker = yf.Ticker(symbol)
        
        # 1. History
        df = ticker.history(period="1y")
        if df.empty:
            return None, None, None
            
        # 2. Info (Handle potential missing keys gracefully)
        info = ticker.info
        
        # 3. News
        news = ticker.news
        
        return df, info, news
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None, None, None

def calculate_technicals(df):
    """
    Adds RSI, MACD, and SMAs using the 'ta' library.
    """
    if len(df) < 50:
        return df  # Not enough data for calculating indicators
    
    df = df.copy()
    
    # RSI (14)
    df['RSI'] = ta.momentum.RSIIndicator(close=df['Close'], window=14).rsi()
    
    # MACD
    macd = ta.trend.MACD(close=df['Close'])
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Hist'] = macd.macd_diff()
    
    # SMAs
    df['SMA_50'] = ta.trend.SMAIndicator(close=df['Close'], window=50).sma_indicator()
    df['SMA_200'] = ta.trend.SMAIndicator(close=df['Close'], window=200).sma_indicator()
    
    return df

def generate_analysis(api_key, symbol, df, info, news):
    """
    Synthesizes data and prompts OpenRouter AI for an HTML report.
    """
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    # Prepare Context Data
    latest = df.iloc[-1]
    last_close = latest['Close']
    rsi = latest['RSI']
    macd_val = latest['MACD']
    sma_50 = latest['SMA_50']
    sma_200 = latest['SMA_200']
    
    # News Summary (Top 3 headlines)
    news_text = ""
    if news:
        for item in news[:3]:
            news_text += f"- {item.get('title', 'No Title')}\n"
    
    # System Prompt
    system_prompt = """
    You are the "Trifecta Analyst", an elite AI combining the skills of a CMT (Technical), 
    CFA (Fundamental), and Sentiment Analyst.
    
    Your Goal: Analyze the provided stock data and output a professional financial report in RAW HTML format.
    
    Requirements:
    1. Do NOT use markdown code blocks (```html). Just output the raw HTML string.
    2. Use inline CSS to style the report for a dark theme (Background #1e2130, Text White).
    3. Use Green (#00ff00) for Bullish points and Red (#ff4444) for Bearish points.
    4. Sections needed: 
       - Executive Summary (3 bullet points).
       - Technical Verdict (Analysis of RSI, MACD, SMAs).
       - Fundamental Snapshot (P/E, Market Cap, Sector context).
       - Sentiment Check (Based on headlines).
       - FINAL VERDICT: STRONG BUY, BUY, HOLD, SELL, or STRONG SELL.
    """
    
    # User Context
    user_content = f"""
    Symbol: {symbol}
    Current Price: {last_close:.2f}
    
    TECHNICALS:
    - RSI: {rsi:.2f} (Over 70=Overbought, Under 30=Oversold)
    - MACD: {macd_val:.4f}
    - SMA 50: {sma_50:.2f}
    - SMA 200: {sma_200:.2f}
    - Price vs SMA 200: {"Bullish (Above)" if last_close > sma_200 else "Bearish (Below)"}
    
    FUNDAMENTALS:
    - Sector: {info.get('sector', 'N/A')}
    - P/E Ratio: {info.get('trailingPE', 'N/A')}
    - Market Cap: {info.get('marketCap', 'N/A')}
    - 52W High: {info.get('fiftyTwoWeekHigh', 'N/A')}
    
    NEWS HEADLINES:
    {news_text}
    """
    
    try:
        response = client.chat.completions.create(
            model="google/gemini-2.0-flash-001",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"<h3 style='color:red'>AI Analysis Failed: {str(e)}</h3>"

# -----------------------------------------------------------------------------
# 3. MAIN UI LAYOUT
# -----------------------------------------------------------------------------

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("OpenRouter API Key", type="password", help="Get key from openrouter.ai")
    
    st.markdown("---")
    
    symbol_input = st.text_input("Ticker Symbol", value="RELIANCE.NS").upper()
    run_btn = st.button("Run Trifecta Analysis")
    
    st.info("Trifecta combines:\n1. Technicals (RSI/MACD)\n2. Fundamentals (P/E)\n3. Sentiment (News)")

# Main Area
st.title("⚡ Trifecta Alpha Terminal")
st.markdown("Advanced AI-Driven Equity Research Dashboard")

if run_btn:
    if not api_key:
        st.warning("Please enter your OpenRouter API Key in the sidebar.")
    else:
        with st.spinner(f"Fetching data and running AI models for {symbol_input}..."):
            # 1. Fetch Data
            df, info, news = fetch_data(symbol_input)
            
            if df is not None and not df.empty:
                # 2. Calculate Technicals
                df = calculate_technicals(df)
                latest = df.iloc[-1]
                
                # 3. Metrics Row
                m1, m2, m3, m4 = st.columns(4)
                
                # Safe formatting helper
                def safe_fmt(val, fmt="{:.2f}"):
                    try:
                        return fmt.format(val)
                    except:
                        return "N/A"

                pe_ratio = info.get('trailingPE')
                wk52_high = info.get('fiftyTwoWeekHigh')
                
                with m1:
                    delta = latest['Close'] - df.iloc[-2]['Close']
                    st.metric("Price", f"{latest['Close']:.2f}", f"{delta:.2f}")
                with m2:
                    st.metric("RSI (14)", f"{latest['RSI']:.2f}")
                with m3:
                    st.metric("P/E Ratio", safe_fmt(pe_ratio))
                with m4:
                    st.metric("52W High", safe_fmt(wk52_high))
                
                # 4. Interactive Chart
                st.subheader("Technical Chart")
                
                fig = go.Figure()
                
                # Candlesticks
                fig.add_trace(go.Candlestick(
                    x=df.index,
                    open=df['Open'], high=df['High'],
                    low=df['Low'], close=df['Close'],
                    name="Price"
                ))
                
                # Overlays
                fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], line=dict(color='orange', width=1.5), name="SMA 50"))
                fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], line=dict(color='#00C9FF', width=1.5), name="SMA 200"))
                
                fig.update_layout(
                    template="plotly_dark",
                    height=500,
                    xaxis_rangeslider_visible=False,
                    paper_bgcolor="#1e2130",
                    plot_bgcolor="#1e2130"
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # 5. AI Analysis (The Verdict)
                st.markdown("---")
                st.subheader("🤖 AI Strategist Verdict")
                
                analysis_html = generate_analysis(api_key, symbol_input, df, info, news)
                
                # Clean up response if AI accidentally added markdown blocks
                clean_html = analysis_html.replace("```html", "").replace("```", "")
                
                components.html(clean_html, height=600, scrolling=True)
                
            else:
                st.error("Invalid Ticker or No Data Found.")

else:
    # Empty State
    st.markdown("""
    <div style='text-align: center; padding: 50px; color: #555;'>
        <h3>Waiting for Input...</h3>
        <p>Enter an API Key and Ticker Symbol in the sidebar to begin analysis.</p>
    </div>
    """, unsafe_allow_html=True)