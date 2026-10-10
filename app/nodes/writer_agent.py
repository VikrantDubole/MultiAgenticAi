import os 
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages, MessagesState
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from rich import print
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    ToolMessage,
)
from app.state import State
from pydantic import BaseModel, Field
from typing import List
load_dotenv()

writer_llm = ChatMistralAI(model = "mistral-small-2603", temperature = 0.7)




#Nodes
WRITER_SYSTEM_PROMPT = (
    "You are an expert LinkedIn content writer. Your job is to write "
    "engaging, professional LinkedIn posts about the given topic. "
    "If the topic requires up-to-date information, statistics, or "
    "current trends, use the web search tool to gather fresh context "
    "before writing. If you have already received feedback on a "
    "previous draft, carefully address every point in the new draft. "
    "Rules for good LinkedIn posts: strong hook in the first line, "
    "1 clear takeaway, easy to skim (short paragraphs), around "
    "150–200 words, ends with a question or call-to-action to invite "
    "engagement. Do not use hashtags."
)

def writer_node(state: State)->dict:
    """Writes the linkenln post"""

    attempt_messages = state.get("attempt_messages", [])
    #print(previous_messages)

    # If writer is coming back AFTER a tool call,
    # do NOT increase attempt.
    #
    # The ToolNode adds a ToolMessage into state["messages"].
    # We can detect it by checking the message type.

    if state.get("messages"):
        last_message = state["messages"][-1]    #Last tool message

    #“Give me last_message.type if it exists. Otherwise give me None.”
    #“If this message has a type attribute, and that type is "tool", then the last message is a tool result.”
        if getattr(last_message, "type", None) == "tool":
            tool_message = last_message
            updated_attempt_messages = (
                attempt_messages + [tool_message]
            )
            #* tuple, ** dict
            messages = [
                SystemMessage(content=WRITER_SYSTEM_PROMPT),
                *updated_attempt_messages
            ]

            response = writer_llm_tools.invoke(messages)
            #History kept for tool call
            #Complete history with last chat 1st attmp(AI response + Last tool msg)
            #if 2nd attmp(AI response + Last tool msg + last attempt)
            return {
                "messages": [response],
                "attempt_messages": updated_attempt_messages + [response]       
            }



    #Starting a new draft / revision attempt
      #.get because initially attempt could be zero
    topic = state["topic"]
    previous_feedback = state["reviewer_feedback"]
    attempt = state.get("attempt",0)+1
    if attempt == 1:
        user_message = (
            f"Write a linkedIn post on this topic {topic}"
            f"if you need current info search the web first"
        )
    else: #when coming back from reflection
        user_message = (
            f"""the previous draft on {topic} needs correction as it was rejected
            Here is the reviewers feedback \n {previous_feedback}\n
            PREVIOUS DRAFT:{state["draft"]}
            Write a new, improved draft that fixes every issue mentioned, do not repeate same mistake
            Try to improve and if needed search again on web
            SELF-REFLECTION:{state["reflection"]}

            Write a substantially improved version.

            Requirements:
            - Fix every issue identified by the reviewer.
            - Follow the strategy from the self-reflection.
            - Do not repeat previous mistakes.
            - Search the web again if current or missing information is needed."""
        )

    human_message = HumanMessage(content=user_message)
    ## kinda storing the learnings usning the previous messages
    messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT),
        human_message
    ]


    response = writer_llm_tools.invoke(messages)
  

    return {
       
        "messages" : [human_message, response],
        #"messages" : [("human", user_message), ("ai",response.content)],  These are same
        # reset ONLY current-attempt context
        "attempt_messages": [
            human_message,
            response
        ],
        "attempt" : attempt,
    }