

import streamlit as st
from retriever import retrieve_context
from generator import generate_answer

# Page configuration
st.set_page_config(
    page_title="AcneAssist",
    page_icon="🌸",
    layout="centered"
)

# App heading
st.title("🌸 AcneAssist")
st.caption("Your AI-powered acne information assistant")

st.markdown("""
Welcome to AcneAssist!

Ask questions about acne, its causes, symptoms,
skincare and treatments. Answers are generated
using information retrieved from our acne reference document.
""")

st.divider()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask me anything about acne...")

if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Searching acne information..."):

            try:
                # Retrieve relevant document chunks
                results = retrieve_context(question, top_k=3)

                # Combine retrieved chunks
                context = "\n\n".join(
                    str(result) for result in results
                )

                # Generate answer
                answer = generate_answer(question, context)

                st.markdown(answer)

                # Save answer in chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")
