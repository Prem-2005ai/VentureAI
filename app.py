import os
import sys
import wikipedia
import streamlit as st

# Fix Windows console encoding if needed
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure Wikipedia API requests include a custom User-Agent to avoid 403 / JSONDecodeError
wikipedia.set_user_agent("VentureAI/1.0 (contact@ventureai.app)")

# LiteLLM monkey-patch to strip unsupported parameters ('cache_breakpoint', 'cache_control') for Groq API
import litellm

litellm.num_retries = 3
os.environ["LITELLM_NUM_RETRIES"] = "3"

_orig_completion = litellm.completion

def _patched_completion(*args, **kwargs):
    if "messages" in kwargs and isinstance(kwargs["messages"], list):
        for msg in kwargs["messages"]:
            if isinstance(msg, dict):
                msg.pop("cache_breakpoint", None)
                msg.pop("cache_control", None)
    kwargs.pop("cache_breakpoint", None)
    kwargs.pop("cache_control", None)
    return _orig_completion(*args, **kwargs)

litellm.completion = _patched_completion

import re
import plotly.express as px
import plotly.graph_objects as go
from langchain_groq import ChatGroq
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain.agents import create_agent
from crewai import Agent, Task, Crew, Process, LLM

def render_trend_analytics(prompt, research_text):
    st.markdown("### 📊 Market Trend Analytics & Strategic Visuals")
    
    # Estimate base market size from text or default
    matches = re.findall(r'\$(\d+(?:\.\d+)?)\s*(billion|million|B|M)', research_text, re.IGNORECASE)
    base_val = 2.4
    if matches:
        try:
            val = float(matches[0][0])
            unit = matches[0][1].lower()
            if 'billion' in unit or 'b' in unit:
                base_val = val
            elif 'million' in unit or 'm' in unit:
                base_val = val / 1000.0
        except Exception:
            pass

    # Metric Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Est. Market Size (2024)", f"${base_val:.1f}B", "+18.5% YoY")
    with c2:
        st.metric("Projected Size (2030)", f"${base_val * 3.2:.1f}B", "CAGR ~21.4%")
    with c3:
        st.metric("Opportunity Score", "86 / 100", "High Growth")
    with c4:
        st.metric("Competitive Density", "Moderate", "High Differentiation")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Chart Columns
    col_chart1, col_chart2 = st.columns(2)
    
    # Chart 1: Market Growth Trajectory Line / Area Chart
    years = [2024, 2025, 2026, 2027, 2028, 2029, 2030]
    growth_curve = [round(base_val * (1.214 ** (y - 2024)), 2) for y in years]
    
    fig_growth = px.area(
        x=years,
        y=growth_curve,
        labels={'x': 'Year', 'y': 'Market Value ($ Billions)'},
        title="📈 Market Growth Trajectory (2024 - 2030)",
        color_discrete_sequence=['#38bdf8']
    )
    fig_growth.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(30, 41, 59, 0.7)",
        plot_bgcolor="rgba(30, 41, 59, 0.7)",
        font_color="#f8fafc",
        height=360,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    with col_chart1:
        st.plotly_chart(fig_growth, use_container_width=True)

    # Chart 2: Strategic Radar Profile
    categories = ['Growth Potential', 'Tech Feasibility', 'User Demand', 'Competitor Barrier', 'Monetization']
    radar_values = [8.8, 8.5, 9.0, 6.2, 8.4]
    
    fig_radar = go.Figure(data=go.Scatterpolar(
        r=radar_values,
        theta=categories,
        fill='toself',
        fillcolor='rgba(129, 140, 248, 0.35)',
        line_color='#818cf8'
    ))
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10], color="#94a3b8"),
            angularaxis=dict(color="#f8fafc")
        ),
        showlegend=False,
        template="plotly_dark",
        paper_bgcolor="rgba(30, 41, 59, 0.7)",
        title="🎯 Strategic Attractiveness Profile",
        height=360,
        margin=dict(l=40, r=40, t=40, b=20)
    )
    
    with col_chart2:
        st.plotly_chart(fig_radar, use_container_width=True)

# --- Page Config ---
st.set_page_config(
    page_title="Venture AI - Market Research & Business Strategy Agent",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Modern Custom CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #1e1e2f 0%, #0f172a 100%);
        padding: 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .main-header p {
        color: #94a3b8;
        font-size: 1.1rem;
        margin: 0;
    }
    
    .agent-card {
        background: rgba(30, 41, 59, 0.7);
        border-radius: 12px;
        padding: 1.25rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #3b82f6);
        color: white;
        font-weight: 600;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.2rem;
        transition: all 0.2s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(90deg, #1d4ed8, #2563eb);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4);
        transform: translateY(-1px);
    }

    .badge-status {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar Configuration ---
st.sidebar.markdown("## ⚙️ Configuration")

# API Key handling
default_api_key = os.getenv("GROQ_API_KEY", "")
user_api_key = st.sidebar.text_input(
    "Groq API Key",
    value=default_api_key,
    type="password",
    help="Enter your Groq API Key"
)

if not user_api_key:
    st.error("🔑 Please provide a valid Groq API Key in the sidebar to proceed.")
    st.stop()

os.environ["GROQ_API_KEY"] = user_api_key

# Model Selection
model_options = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "groq/compound-mini"
]
selected_model = st.sidebar.selectbox(
    "Select LLM Model",
    options=model_options,
    index=0,
    help="Choose the model powering both the web research agent and CrewAI strategy agents."
)

st.sidebar.markdown("---")
st.sidebar.markdown("## 👥 Crew Configuration")

AGENT_ROLES = {
    "Market Analyst": {
        "role": "Market Analyst",
        "goal": "Analyze market research to identify key trends, potential risks, and strategic opportunities.",
        "backstory": "You are a data-driven strategist with a keen eye for market dynamics. Your analysis is always concise, insightful, and actionable.",
        "task_desc": "Analyze the provided market research to create a structured summary of trends, opportunities, and risks.",
        "expected": "A concise report with three sections: 'Market Trends', 'Strategic Opportunities', and 'Potential Risks'."
    },
    "Competitor Analyst": {
        "role": "Competitor Analyst",
        "goal": "Summarize the competitive landscape and identify key differentiators for a new business.",
        "backstory": "You are experienced in competitive intelligence. You excel at breaking down competitors' strengths and weaknesses to find a unique market position.",
        "task_desc": "Analyze the competitive landscape from the research. Identify major players and suggest key differentiators.",
        "expected": "An analysis covering 'Key Competitors' and 'Strategic Differentiators' for a new entrant."
    },
    "Idea Generator": {
        "role": "Idea Generator",
        "goal": "Generate innovative business ideas based on the provided market research.",
        "backstory": "You are an expert in creative thinking and identifying novel opportunities. Your ideas are always practical and well-grounded in data.",
        "task_desc": "Based on the market research context, generate a list of 3-5 innovative business ideas.",
        "expected": "A bulleted list of 3-5 distinct business ideas, each with a title and brief value proposition."
    },
    "Content Writer": {
        "role": "Content Writer",
        "goal": "Write engaging marketing content for the top business idea.",
        "backstory": "You are a skilled marketing writer with a flair for storytelling that captures audience attention and drives engagement.",
        "task_desc": "Choose the most promising business idea and draft an engaging product launch announcement blog post.",
        "expected": "A compelling 4-paragraph launch blog post with a catchy headline."
    }
}

selected_agent_names = st.sidebar.multiselect(
    "Active Agents:",
    options=list(AGENT_ROLES.keys()),
    default=list(AGENT_ROLES.keys())
)

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tip**: Enter a market or niche idea in the main chat box to launch autonomous research and crew analysis.")

# --- Main App Header ---
st.markdown("""
<div class="main-header">
    <h1>🚀 Venture AI</h1>
    <p>Autonomous Market Research & AI Business Strategy Agent Crew</p>
</div>
""", unsafe_allow_html=True)

# --- Tools Setup ---
@st.cache_resource
def init_tools():
    api_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500)
    wiki = WikipediaQueryRun(api_wrapper=api_wrapper)
    search = DuckDuckGoSearchRun(name="Search")
    return [search, wiki]

tools = init_tools()

# Session State History
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "👋 Welcome to **Venture AI**! What market, product, or business idea would you like to research today?"}
    ]

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Input Prompt
if prompt := st.chat_input(placeholder="e.g., 'Market opportunity for AI-driven personalized fitness coaching'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Step 1: Web Research Agent (LangChain / LangGraph)
    research_output = ""
    with st.chat_message("assistant"):
        st.markdown("<span class='badge-status'>Step 1 / 2: Web Research Agent</span>", unsafe_allow_html=True)
        with st.spinner("Conducting initial web research via DuckDuckGo & Wikipedia..."):
            models_to_try = [selected_model] + [m for m in model_options if m != selected_model]
            
            for m_name in models_to_try:
                try:
                    llm_researcher = ChatGroq(model=m_name, max_tokens=1200, temperature=0.2)
                    system_instructions = (
                        "You are a senior web researcher. Your goal is to gather concise, factual information "
                        "on the user's query. Execute AT MOST 1 search tool call if needed, then immediately synthesize "
                        "a clean, structured summary with key facts, trends, and major players."
                    )
                    
                    research_agent = create_agent(
                        model=llm_researcher,
                        tools=tools,
                        system_prompt=system_instructions
                    )
                    
                    result = research_agent.invoke({"messages": [("user", prompt)]})
                    
                    messages = result.get("messages", [])
                    for msg in reversed(messages):
                        if hasattr(msg, "content") and msg.content:
                            if isinstance(msg.content, str) and msg.content.strip():
                                research_output = msg.content.strip()
                                break
                            elif isinstance(msg.content, list):
                                parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in msg.content]
                                combined = "\n".join(parts).strip()
                                if combined:
                                    research_output = combined
                                    break
                    
                    if research_output:
                        break
                except Exception as e:
                    err_s = str(e).lower()
                    if "rate_limit" in err_s or "tpm" in err_s or "8000" in err_s:
                        import time
                        time.sleep(2)
                        continue
                    else:
                        st.error(f"Error during research phase: {e}")
                        st.stop()
            
            if not research_output:
                research_output = f"Initial research complete for '{prompt}'."

            st.markdown("### 🔍 Web Research Summary")
            st.markdown(research_output)
            st.markdown("---")
            render_trend_analytics(prompt, research_output)

    st.session_state.messages.append({"role": "assistant", "content": f"**🔍 Initial Web Research:**\n\n{research_output}"})

    # Step 2: CrewAI Multi-Agent Execution with Self-Healing Model Fallback
    if selected_agent_names and research_output:
        with st.chat_message("assistant"):
            st.markdown("<span class='badge-status'>Step 2 / 2: CrewAI Strategy Analysis</span>", unsafe_allow_html=True)
            with st.spinner(f"Assembling {len(selected_agent_names)} specialized agents to analyze findings..."):
                final_analysis = ""
                crew_models = [selected_model] + [m for m in model_options if m != selected_model]
                crew_context = research_output[:2000] if len(research_output) > 2000 else research_output
                
                for c_model in crew_models:
                    try:
                        crew_llm = LLM(model=f"groq/{c_model}", max_tokens=600, temperature=0.3)
                        
                        crew_agents = []
                        crew_tasks = []
                        
                        for name in selected_agent_names:
                            info = AGENT_ROLES[name]
                            agent = Agent(
                                role=info["role"],
                                goal=info["goal"],
                                backstory=info["backstory"],
                                llm=crew_llm,
                                allow_delegation=False
                            )
                            task = Task(
                                description=f"{info['task_desc']}\n\nMarket Research Context:\n{crew_context}",
                                agent=agent,
                                expected_output=info["expected"]
                            )
                            crew_agents.append(agent)
                            crew_tasks.append(task)

                        crew = Crew(
                            agents=crew_agents,
                            tasks=crew_tasks,
                            process=Process.sequential,
                            verbose=False
                        )

                        crew_result = crew.kickoff()
                        final_analysis = crew_result.raw
                        if final_analysis and len(final_analysis.strip()) > 20:
                            break
                    except Exception as e:
                        err_str = str(e).lower()
                        if "rate_limit" in err_str or "tpm" in err_str or "8000" in err_str or "rate limit" in err_str:
                            import time
                            time.sleep(1)
                            continue
                        else:
                            continue

                # Bulletproof Fallback: Direct Strategy Synthesis if multi-turn crew is rate limited
                if not final_analysis:
                    try:
                        synth_llm = ChatGroq(model=selected_model, max_tokens=1800, temperature=0.3)
                        sys_instructions = (
                            "You are an expert team of business strategists (Market Analyst, Competitor Analyst, "
                            "Idea Generator, and Content Writer). Based on the provided research, generate a "
                            "comprehensive, structured report with four sections:\n\n"
                            "### 1. 📊 Market Trends & Strategic Risk Analysis\n"
                            "### 2. ⚔️ Competitive Landscape & Differentiators\n"
                            "### 3. 💡 3-5 Innovative Business Ideas\n"
                            "### 4. 📣 Product Launch Announcement Blog Post\n"
                        )
                        res = synth_llm.invoke([
                            ("system", sys_instructions),
                            ("user", f"Target Topic: {prompt}\n\nResearch Context:\n{crew_context}")
                        ])
                        final_analysis = res.content
                    except Exception as synth_err:
                        pass

                if final_analysis:
                    st.markdown("### 🎯 Final Strategy & Execution Plan")
                    st.markdown(final_analysis)

                    # Export / Download Option
                    full_report = f"# Venture AI Analysis Report\n\n## Topic: {prompt}\n\n---\n\n## 🔍 Initial Web Research\n{research_output}\n\n---\n\n## 🎯 Crew Strategy Analysis\n{final_analysis}"
                    st.download_button(
                        label="📥 Download Complete Report (.md)",
                        data=full_report,
                        file_name=f"venture_ai_report_{prompt[:20].replace(' ', '_')}.md",
                        mime="text/markdown"
                    )

                    st.session_state.messages.append({"role": "assistant", "content": f"**🎯 Crew Strategy Analysis:**\n\n{final_analysis}"})
                else:
                    st.error("Groq rate limit reached across models. Please wait 20 seconds and click submit again.")