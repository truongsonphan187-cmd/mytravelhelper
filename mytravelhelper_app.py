import streamlit as st

from travel_analysis import MAX_TEXT_LENGTH, analyze_request, analyze_review, load_model


st.set_page_config(page_title="MyTravelHelper")


@st.cache_resource
def get_model(name):
    return load_model(name)


st.title("MyTravelHelper")
mode = st.radio("What do you want to analyze?", ["Travel review", "Travel request"], horizontal=True)

if mode == "Travel review":
    example = "The room was clean, but the food was cold. The hotel was close to the airport."
else:
    example = "Find a hotel in London for 3 nights from June 12 under $200."

with st.form("analysis_form"):
    text = st.text_area("Enter text in English", placeholder=example, max_chars=MAX_TEXT_LENGTH)
    submitted = st.form_submit_button("Analyze", type="primary")

if submitted:
    text = text.strip()
    if not text:
        st.warning("Enter some text first.")
    else:
        try:
            with st.spinner("Analyzing text. The first run may need to download models."):
                classifier = get_model("classification")
                if mode == "Travel review":
                    result = analyze_review(text, get_model("sentiment"), classifier)
                else:
                    result = analyze_request(text, classifier, get_model("entities"))
        except (OSError, RuntimeError, ValueError) as error:
            st.error(f"Analysis failed. Check the model download and try again. Details: {error}")
            st.stop()

        if mode == "Travel review":
            st.subheader("Overall sentiment")
            overall = result["overall"]
            st.write(f"{overall['label'].title()} ({overall['score']:.0%})")

            st.subheader("Sentiment by aspect")
            if result["aspects"]:
                st.table([
                    {"Aspect": item["aspect"], "Sentiment": item["label"].title(), "Evidence": item["evidence"]}
                    for item in result["aspects"]
                ])
            else:
                st.write("No supported aspects were found.")

            st.subheader("Topics")
            if result["topics"]:
                for topic in result["topics"]:
                    st.write(f"- {topic['label'].capitalize()}")
            else:
                st.write("No topics passed the score threshold.")
        else:
            st.subheader("Main intent")
            intent = result["intent"]
            st.write(f"{intent['label'].capitalize()} ({intent['score']:.0%})")

            st.subheader("Entities")
            if result["entities"]:
                st.table([{"Type": item["type"], "Value": item["value"]} for item in result["entities"]])
            else:
                st.write("No entities were found.")
