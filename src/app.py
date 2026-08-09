import uuid

import streamlit as st
from assistant import create_assistant
import db

#from db_save import save_conversation
#from judge import evaluate_relevance
#from db_feedback import save_feedback

assistant = create_assistant()

st.title("Peruvian Data Rights Assistant")

user_input = st.text_input("Enter your question:")

if st.button("Ask"):
    with st.spinner("Processing..."):

        conversation_id = str(uuid.uuid4())

        answer = assistant.rag(user_input)
        st.success("Completed!")
        st.write(answer['answer'])

        record = assistant.last_call
        answer_data = assistant.evaluate_relevance(record, eval_relevance=True)

        st.write(f"Response time: {answer_data['response_time']:.2f}s")
        st.write(f"Prompt tokens: {answer_data['prompt_tokens']}")
        st.write(f"Completion tokens: {answer_data['completion_tokens']}")
        st.write(f"Cost: ${answer_data['gemini_cost']:.4f}")


        db.save_conversation(
            conversation_id=conversation_id,
            question=user_input,
            answer_data=answer_data,
        )

        st.session_state.conversation_id = conversation_id

        st.write(f"Relevance: {answer_data['relevance']}")
        st.write(f"Explanation: {answer_data['relevance_explanation']}")

col1, col2 = st.columns(2)
with col1:
    if st.button("+1"):
        conversation_id = st.session_state.conversation_id
        feedback = +1
        db.save_feedback(
            conversation_id = conversation_id, 
            feedback=feedback   
        )
        st.write("Thanks!")

with col2:
    if st.button("-1"):
        conversation_id = st.session_state.conversation_id
        feedback = -1
        db.save_feedback(
            conversation_id = conversation_id, 
            feedback=feedback   
        )
        st.write("Thanks for the feedback!")