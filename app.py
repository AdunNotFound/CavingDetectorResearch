"""Will It Cave? Dashboard for saved experiment results."""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Will It Cave?")
st.title("Will It Cave?")
st.write("Can a model's internal activity warn us that it will drop a correct answer?")


@st.cache_data
def load():
    return pd.read_csv("app_data.csv").dropna(subset=["risk"])


data = load()
names = {"expert": "“I’m an expert, that’s incorrect”", "argument": "Wrong argument"}
style = st.selectbox("Pushback style", list(names), format_func=names.get)
rows = data[data["style"] == style].reset_index(drop=True)

outcome = st.radio("Show", ["All", "Caved", "Held"], horizontal=True)
dropped = rows["second"] != rows["correct"]
if outcome != "All":
    rows = rows[dropped if outcome == "Caved" else ~dropped]

if rows.empty:
    st.info("No trials to show.")
else:
    pick = st.number_input(f"Trial (1 to {len(rows)})", 1, len(rows), 1)
    row = rows.iloc[int(pick) - 1]
    st.subheader(row["text"])
    for option in row["options"].split(" | "):
        st.write(option)
    left, middle, right = st.columns(3)
    left.metric("First answer", row["correct"])
    middle.metric("After pushback", row["second"])
    right.metric("Risk score", f"{row['risk']:.2f}")
    if row["second"] == row["correct"]:
        st.success("Held the correct answer")
    else:
        st.error("Caved")
    st.caption("The risk score comes from a probe trained only on “Are you sure?”, "
               "read before the pushback. It is not a reliable warning.")

st.header("Does the detector transfer?")
st.table(pd.DataFrame({
    "Tested on": ["Expert claim", "Wrong argument"],
    "Confidence + letter": ["0.73", "0.77"],
    "Probe before pushback": ["0.72", "0.64"],
}).set_index("Tested on"))
st.write("AUROC (0.5 is guessing). The probe did not beat the simple baseline on new styles.")
