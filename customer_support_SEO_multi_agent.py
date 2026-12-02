import asyncio
import os
import re
from typing import Any, Dict, List, Sequence

import httpx
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import ChatAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.messages import (
    BaseAgentEvent,
    BaseChatMessage,
    TextMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)
from autogen_agentchat.teams import SelectorGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()

st.set_page_config(
    page_title="Multi-Agent Customer Support Chatbot",
    page_icon="🎧",
    layout="wide",
)

SUPPORT_KNOWLEDGE_BASE: Dict[str, List[Dict[str, Any]]] = {
    "billing": [
        {
            "topic": "Payment Declined & Failed Renewals",
            "keywords": ["payment", "card", "declined", "invoice", "billing", "charge"],
            "resolution": "Verify card expiration, billing address/AVS, and 3DS prompts; update payment details under Billing > Payment Methods and check automatic retry status.",
        },
        {
            "topic": "Subscriptions, Upgrades & Refunds",
            "keywords": ["subscription", "refund", "cancel", "plan", "upgrade", "invoice"],
            "resolution": "Plan changes apply immediately or at the next cycle depending on tier; check invoice history and refund eligibility under Billing > Invoices.",
        },
    ],
    "accounts": [
        {
            "topic": "Login, Password Reset & 2FA Recovery",
            "keywords": ["login", "password", "2fa", "mfa", "authenticator", "locked", "account"],
            "resolution": "Use a backup recovery code or complete identity verification to reset 2FA or unlock sign-in access.",
        },
        {
            "topic": "SSO / SAML & User Roles",
            "keywords": ["sso", "saml", "role", "permission", "access", "user", "invite"],
            "resolution": "Confirm IdP ACS/Entity ID configuration, group/role mapping, and active user provisioning status.",
        },
    ],
    "it": [
        {
            "topic": "Webhooks, APIs & Rate Limits",
            "keywords": ["webhook", "api", "429", "502", "503", "timeout", "token", "integration"],
            "resolution": "Check webhook response times (<5s HTTP 2xx) and signature verification, implement exponential backoff for 429s, and verify API key scopes.",
        },
        {
            "topic": "Workstation, VPN & Internal Systems",
            "keywords": ["vpn", "wifi", "laptop", "docker", "server", "certificate", "network"],
            "resolution": "Reconnect VPN/network, clear cached credentials or TLS/proxy settings, and inspect service/container logs.",
        },
    ],
    "help_desk": [
        {
            "topic": "General Support & Help Articles",
            "keywords": ["help", "guide", "how to", "ticket", "status", "faq", "support"],
            "resolution": "Provide clear step-by-step self-service instructions, highlight relevant help center topics, and note when to escalate a ticket.",
        },
    ],
}

SUPPORT_DEPARTMENTS = {
    "Billing_Agent": {
        "icon": "💰",
        "dept": "Billing",
        "status": "Available",
        "desc": "Payments, invoices, refunds, plans, and subscriptions",
    },
    "Accounts_Agent": {
        "icon": "🔐",
        "dept": "Accounts",
        "status": "Available",
        "desc": "Sign-in, password resets, 2FA, SSO, and user permissions",
    },
    "IT_Agent": {
        "icon": "💻",
        "dept": "IT",
        "status": "Available",
        "desc": "APIs, webhooks, error codes, VPN/network, and system issues",
    },
    "Help_Desk_Agent": {
        "icon": "🎧",
        "dept": "Help Desk",
        "status": "Available",
        "desc": "General how-tos, troubleshooting guides, FAQs, and URL checks",
    },
}


def _search_kb(domain: str, query: str) -> Dict[str, Any]:
    entries = SUPPORT_KNOWLEDGE_BASE.get(domain, [])
    tokens = [t.lower() for t in re.findall(r"\w+", query) if len(t) > 2]
    scored = []
    for item in entries:
        haystack = f"{item['topic']} {' '.join(item['keywords'])} {item['resolution']}".lower()
        score = sum(1 for tok in tokens if tok in haystack)
        scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return {
        "domain": domain,
        "query": query,
        "matches": [item for _, item in scored[:2]],
    }


async def search_billing_kb(query: str) -> Dict[str, Any]:
    """Search Billing knowledge base for payments, invoices, refunds, and subscriptions."""
    return _search_kb("billing", query)


async def search_accounts_kb(query: str) -> Dict[str, Any]:
    """Search Accounts knowledge base for login, 2FA, SSO, password resets, and permissions."""
    return _search_kb("accounts", query)


async def search_it_kb(query: str) -> Dict[str, Any]:
    """Search IT knowledge base for APIs, webhooks, errors, VPN/network, and system issues."""
    return _search_kb("it", query)


async def search_help_desk_kb(query: str) -> Dict[str, Any]:
    """Search Help Desk knowledge base for general support guides, FAQs, and workflows."""
    return _search_kb("help_desk", query)


async def inspect_help_url(url: str) -> Dict[str, Any]:
    """Fetch a live webpage or help URL and inspect basic title, metadata, and headings."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "Support-Hub/1.0"})
        soup = BeautifulSoup(resp.text, "html.parser")

        title = soup.title.string.strip() if soup.title and soup.title.string else "Missing"
        meta_desc_el = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
        meta_desc = meta_desc_el.get("content", "").strip() if meta_desc_el else "Missing"
        h1_tags = [h.get_text(" ", strip=True) for h in soup.find_all("h1")]

        return {
            "url": str(resp.url),
            "status_code": resp.status_code,
            "title": title,
            "meta_description": meta_desc,
            "h1_tags": h1_tags[:5],
        }
    except Exception as exc:
        return {"url": url, "error": str(exc)}


def create_support_team() -> SelectorGroupChat:
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    model_client = OpenAIChatCompletionClient(
        model=model,
        api_key=api_key,
    )

    router_agent = AssistantAgent(
        name="Support_Router_Agent",
        model_client=model_client,
        description="Routes each support query to ONLY ONE matching agent: Billing_Agent, Accounts_Agent, IT_Agent, or Help_Desk_Agent.",
        system_message=(
            "You are Support_Router_Agent. Read the user's message and output ONLY ONE exact agent name "
            "that best fits the request:\n"
            "- Billing_Agent: payments, failed cards, invoices, refunds, subscriptions, plans.\n"
            "- Accounts_Agent: login, password reset, 2FA/MFA, SSO, user access, roles/permissions.\n"
            "- IT_Agent: APIs, webhooks, 429/502 errors, VPN, network, servers, technical/system issues.\n"
            "- Help_Desk_Agent: general support questions, how-to guides, FAQs, help pages, ticket guidance.\n\n"
            "Output ONLY the exact agent name. Do not write anything else."
        ),
    )

    billing_agent = AssistantAgent(
        name="Billing_Agent",
        model_client=model_client,
        tools=[search_billing_kb],
        description="Handles Billing queries: payments, invoices, refunds, and subscriptions.",
        system_message=(
            "You are the Billing support agent. Call `search_billing_kb` first with the user's query, "
            "then provide a clear, helpful, step-by-step response."
        ),
    )

    accounts_agent = AssistantAgent(
        name="Accounts_Agent",
        model_client=model_client,
        tools=[search_accounts_kb],
        description="Handles Accounts queries: login, 2FA, SSO, password resets, and permissions.",
        system_message=(
            "You are the Accounts support agent. Call `search_accounts_kb` first with the user's query, "
            "then provide a clear, helpful, step-by-step response."
        ),
    )

    it_agent = AssistantAgent(
        name="IT_Agent",
        model_client=model_client,
        tools=[search_it_kb, inspect_help_url],
        description="Handles IT queries: APIs, webhooks, error codes, network/VPN, and technical systems.",
        system_message=(
            "You are the IT support agent. Call `search_it_kb` first (and `inspect_help_url` if a URL is provided), "
            "then provide a clear, practical technical response."
        ),
    )

    help_desk_agent = AssistantAgent(
        name="Help_Desk_Agent",
        model_client=model_client,
        tools=[search_help_desk_kb, inspect_help_url],
        description="Handles Help Desk queries: general support, how-tos, FAQs, and help links.",
        system_message=(
            "You are the Help Desk support agent. Call `search_help_desk_kb` first (and `inspect_help_url` if a URL is provided), "
            "then provide a clear, friendly, step-by-step response."
        ),
    )

    agent_map: Dict[str, ChatAgent] = {
        "Billing_Agent": billing_agent,
        "Accounts_Agent": accounts_agent,
        "IT_Agent": it_agent,
        "Help_Desk_Agent": help_desk_agent,
    }

    def single_agent_selector(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> str | None:
        if not messages:
            return router_agent.name

        last_msg = messages[-1]

        if last_msg.source == "user":
            return router_agent.name

        if last_msg.source == router_agent.name and isinstance(last_msg, TextMessage):
            text = last_msg.content.strip()
            for agent_name in agent_map:
                if re.search(rf"\b{re.escape(agent_name)}\b", text):
                    return agent_name
            return "Help_Desk_Agent"

        if last_msg.source in agent_map and isinstance(last_msg, ToolCallExecutionEvent):
            return last_msg.source

        return None

    termination = MaxMessageTermination(max_messages=5)

    return SelectorGroupChat(
        participants=[
            router_agent,
            billing_agent,
            accounts_agent,
            it_agent,
            help_desk_agent,
        ],
        model_client=model_client,
        selector_func=single_agent_selector,
        termination_condition=termination,
        allow_repeated_speaker=True,
    )


async def run_support_agent(user_message: str):
    team = create_support_team()
    routed_agent = None
    tools_used: List[str] = []
    answer = ""

    async for event in team.run_stream(task=user_message):
        if isinstance(event, ToolCallRequestEvent):
            for call in event.content:
                tools_used.append(call.name)
        elif isinstance(event, TextMessage) and event.source != "user":
            if event.source == "Support_Router_Agent":
                for name in SUPPORT_DEPARTMENTS:
                    if re.search(rf"\b{re.escape(name)}\b", event.content.strip()):
                        routed_agent = name
                        break
            else:
                routed_agent = event.source
                if event.content.strip():
                    answer = event.content.strip()

    return routed_agent, tools_used, answer


# --- Header ---
st.title("Multi agent customer support")
st.caption("Here is an AI-Powered Customer Support System with Automatic Agent Routing")
st.divider()

# --- 4-Agent Status Row ---
dept_cols = st.columns(4)
for col, (_, info) in zip(dept_cols, SUPPORT_DEPARTMENTS.items()):
    with col:
        st.caption(f"{info['icon']} {info['dept']}")
        st.markdown(f"### {info['status']}")

st.divider()

# --- Chat History ---
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.chat_message("assistant", avatar="🎧"):
    st.markdown("### Welcome to Customer Support!")
    st.markdown("I am your AI-powered support assistant.")
    st.markdown("You can ask questions related to:")
    for info in SUPPORT_DEPARTMENTS.values():
        st.markdown(f"- **{info['dept']}**: {info['desc']}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🎧" if msg["role"] == "assistant" else None):
        if msg["role"] == "assistant" and msg.get("agent"):
            info = SUPPORT_DEPARTMENTS.get(msg["agent"], {"icon": "🤖", "dept": msg["agent"]})
            meta = f"{info['icon']} Routed to **{info['dept']}** (`{msg['agent']}`)"
            if msg.get("tools"):
                meta += " · " + ", ".join(f"`{t}`" for t in msg["tools"])
            st.caption(meta)
        st.markdown(msg["content"])

prompt = st.chat_input("How can I help you today? (Billing, Accounts, IT, or Help Desk)")

if prompt:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("`OPENAI_API_KEY` is missing in your environment or `.env` file.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🎧"):
            with st.spinner("Routing your request to the matching agent..."):
                routed_agent, tools_used, answer = asyncio.run(run_support_agent(prompt))

            if routed_agent:
                info = SUPPORT_DEPARTMENTS.get(routed_agent, {"icon": "🤖", "dept": routed_agent})
                meta = f"{info['icon']} Routed to **{info['dept']}** (`{routed_agent}`)"
                if tools_used:
                    meta += " · " + ", ".join(f"`{t}`" for t in tools_used)
                st.caption(meta)
            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "agent": routed_agent,
                "tools": tools_used,
                "content": answer,
            }
        )