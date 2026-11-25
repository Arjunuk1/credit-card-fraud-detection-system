import json

import pandas as pd
import streamlit as st

from prepare_fraud_data import prepare_dataset


st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("Credit Card Fraud Detection")
st.caption("CE-2: transaction data profiling, cleaning, and preparation")
st.info(
    "This milestone prepares the ULB transaction dataset for analysis. "
    "It does not yet train a fraud classifier or make live fraud predictions."
)

uploaded_file = st.file_uploader(
    "Upload the ULB creditcard.csv dataset", type=["csv"]
)

if uploaded_file is None:
    st.markdown(
        "Download the ULB dataset and upload `creditcard.csv`. "
        "For reproducible files and visualizations, run "
        "`python prepare_fraud_data.py data/creditcard.csv`."
    )
else:
    if st.button("Prepare dataset"):
        try:
            source = pd.read_csv(uploaded_file)
            prepared = prepare_dataset(source, source_name=uploaded_file.name)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
            st.error(f"Could not prepare this dataset: {error}")
            st.stop()

        profile = prepared.profile
        if not profile["input_shape_matches_reference"]:
            st.warning(
                "The uploaded CSV dimensions differ from the commonly cited "
                "284,807 × 31 version. The actual dimensions are shown below."
            )
        if not profile["duplicate_count_matches_reference"]:
            st.warning(
                "The exact-duplicate count differs from the commonly reported "
                "1,081. The measured count is shown below; dataset mirrors can vary."
            )

        columns = st.columns(4)
        columns[0].metric("Rows after cleaning", f"{len(prepared.cleaned):,}")
        columns[1].metric(
            "Exact duplicates removed",
            f"{profile['duplicate_rows_removed']:,}",
        )
        columns[2].metric(
            "Fraud cases",
            f"{profile['class_counts_after_cleaning'].get('1', 0):,}",
        )
        columns[3].metric(
            "Zero-amount transactions retained",
            f"{profile['zero_amount_transactions_retained']:,}",
        )

        st.subheader("Dataset profile")
        st.write(
            f"Input shape: **{profile['input_shape'][0]:,} × "
            f"{profile['input_shape'][1]}** · "
            f"Cleaned shape: **{profile['cleaned_shape'][0]:,} × "
            f"{profile['cleaned_shape'][1]}**"
        )
        st.dataframe(pd.DataFrame(profile["columns"]), use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.subheader("Class distribution")
            st.bar_chart(prepared.cleaned["Class"].value_counts().sort_index())
        with right:
            st.subheader("Top features by mutual information")
            top_features = prepared.feature_rankings.head(15).set_index("feature")
            st.bar_chart(top_features[["mutual_information"]])

        st.subheader("Validation and preprocessing")
        st.write(
            f"- Missing values after cleaning: **{profile['missing_values_after']}**\n"
            f"- Time range: **{profile['ranges']['Time']['min']:,.2f}–"
            f"{profile['ranges']['Time']['max']:,.2f} seconds**\n"
            f"- Amount range: **{profile['ranges']['Amount']['min']:,.2f}–"
            f"{profile['ranges']['Amount']['max']:,.2f}**\n"
            f"- Stratified split: **{profile['split']['train_rows']:,} train / "
            f"{profile['split']['test_rows']:,} test rows**"
        )
        st.caption(profile["time_feature_note"])
        st.caption(profile["categorical_encoding"])

        st.download_button(
            "Download dataset profile (JSON)",
            data=json.dumps(profile, indent=2),
            file_name="dataset_profile.json",
            mime="application/json",
        )
        st.download_button(
            "Download feature rankings (CSV)",
            data=prepared.feature_rankings.to_csv(index=False),
            file_name="feature_rankings.csv",
            mime="text/csv",
        )
