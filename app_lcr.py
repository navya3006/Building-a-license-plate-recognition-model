import streamlit as st
import os
import subprocess

st.set_page_config(page_title="License Plate Recognition", page_icon="🚗")
st.title("🚗 License Plate Recognition System")

uploaded_file = st.file_uploader("Upload a vehicle video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded video temporarily
    with open("temp_video.mp4", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("Video uploaded successfully!")
    
    # Display the original video
    st.subheader("Original Video")
    st.video(uploaded_file)

    if st.button("Start Detection"):
        progress_text = "Processing frames. This may take a minute..."
        my_bar = st.progress(0, text=progress_text)
        
        # Use subprocess for better reliability than os.system
        try:
            with st.spinner('Running YOLO v11 + EasyOCR...'):
                result = subprocess.run(["python", "license_plate_detection.py"], capture_output=True, text=True)
            
            if result.returncode == 0:
                st.success("Processing complete!")

                import time
                time.sleep(2)
                
                # Check for output video
                if os.path.exists("output_with_licensev3.mp4"):
                    st.subheader("Processed Video")
                    # Note: If video doesn't play, see Backend fix below for H.264 encoding
                    with open("output_with_licensev3.mp4", "rb") as video_file:
                        video_bytes = video_file.read()
                        st.video(video_bytes)

                # Download Results
                if os.path.exists("detected_plates.csv"):
                    with open("detected_plates.csv", "rb") as f:
                        st.download_button(
                            label="Download Detection CSV",
                            data=f,
                            file_name="detected_plates.csv",
                            mime="text/csv"
                        )
            else:
                st.error(f"Error in backend script: {result.stderr}")
        except Exception as e:
            st.error(f"An error occurred: {e}")