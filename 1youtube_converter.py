import streamlit as st
import os
import tempfile
import whisper
import yt_dlp
import shutil
from transformers import pipeline

# --- Function to download audio from YouTube ---
@st.cache_resource
def download_audio(url):
    """Downloads audio from a YouTube URL and returns the path to the file."""
    try:
        temp_dir = tempfile.mkdtemp()
        output_path = os.path.join(temp_dir, "audio.%(ext)s")

        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': output_path,
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '192',
            }],
            'quiet': True,
            'verbose': False
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            st.info("Downloading audio from YouTube... 🎧")
            ydl.download([url])

        # Find the downloaded file
        for file in os.listdir(temp_dir):
            if file.startswith("audio.") and file.endswith(".mp3"):
                return os.path.join(temp_dir, file)
    except Exception as e:
        st.error(f"Error downloading audio: {e}")
        return None

# --- Function to transcribe audio ---
@st.cache_resource
def transcribe_audio(audio_path, language=None):
    """Transcribes an audio file using the Whisper model."""
    try:
        st.info("Loading Whisper model... 🧠")
        # Load a multilingual model
        model = whisper.load_model("base", device="cpu")
        
        st.info("Transcribing audio... ✍️ This may take a few moments.")
        
        # Pass the language hint if provided
        if language:
            result = model.transcribe(audio_path, language=language)
        else:
            result = model.transcribe(audio_path)
        
        return result["text"]
    except Exception as e:
        st.error(f"Error transcribing audio: {e}")
        return None

# --- Function to get video info (title and thumbnail) ---
@st.cache_data
def get_video_info(url):
    """
    Fetches the video title and thumbnail URL from a YouTube video
    without downloading the entire video.
    """
    try:
        ydl_opts = {
            'quiet': True,
            'verbose': False,
            'skip_download': True, # We only need the info, not the file
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                "title": info.get("title", "Video Title Not Found"),
                "thumbnail": info.get("thumbnail")
            }
    except Exception:
        # Return None on any error so the app doesn't crash
        return {"title": None, "thumbnail": None}

# --- Function to summarize and categorize transcript ---
@st.cache_data
def analyze_transcript(text):
    """Summarizes and categorizes the given text using a pre-trained model."""
    try:
        st.info("Generating summary and categories... 🤖")
        
        # Load the summarization pipeline
        summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
        
        # Split text into chunks if it's too long
        max_chunk_length = 1000
        text_chunks = [text[i:i+max_chunk_length] for i in range(0, len(text), max_chunk_length)]
        
        summaries = []
        for chunk in text_chunks:
            summaries.append(summarizer(chunk, max_length=150, min_length=30, do_sample=False)[0]['summary_text'])
        
        full_summary = " ".join(summaries)

        # Load the zero-shot classification pipeline
        classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        candidate_labels = ["education", "technology", "news", "entertainment", "sports", "comedy", "vlog", "tutorial", "science", "finance"]
        classification = classifier(text, candidate_labels=candidate_labels)
        
        # Get the top category
        category = classification['labels'][0]
        confidence = classification['scores'][0]
        
        return full_summary, f"{category} (Confidence: {confidence:.2f})"
    except Exception as e:
        st.error(f"Error analyzing transcript: {e}")
        return None, None

# --- Streamlit UI ---
def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(page_title="YouTube Analysis App 📝", page_icon="📝")

    st.title("Automated YouTube Video Transcriber, Summarizer, and Categorizer")
    st.markdown("""
    This app automatically transcribes, summarizes, and categorizes the content of any public YouTube video.
    It now supports multilingual transcription. Simply paste a YouTube URL below and click 'Get Transcript & Analysis' to get started.
    """)

    youtube_url = st.text_input("Enter YouTube Video URL:", help="e.g., https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    # Dropdown for language selection
    language_options = {
        "Auto-detect": None,
        "Hindi": "hi",
        "Telugu": "te",
        "Tamil": "ta",
        "Malayalam": "ml",
        "English": "en",
        # Add more languages as needed
    }
    selected_language_name = st.selectbox("Select Transcription Language:", list(language_options.keys()))
    selected_language_code = language_options[selected_language_name]

    # Display video info if a valid URL is provided
    if youtube_url and ("youtube.com" in youtube_url or "youtu.be" in youtube_url):
        video_info = get_video_info(youtube_url)
        if video_info["title"] and video_info["thumbnail"]:
            st.subheader(f"Video: {video_info['title']}")
            st.image(video_info["thumbnail"], caption=video_info["title"])
        elif video_info["title"]: # Fallback if thumbnail isn't found
            st.subheader(f"Video: {video_info['title']}")
        else:
            st.warning("Could not retrieve video information. Please check the URL.")

    if st.button("Get Transcript & Analysis"):
        if not youtube_url:
            st.error("Please enter a valid YouTube URL.")
            return
        
        with st.spinner("Processing... This may take a while for longer videos."):
            audio_file = download_audio(youtube_url)
            
            if audio_file:
                transcription = transcribe_audio(audio_file, language=selected_language_code)
                
                # Clean up the temporary directory after transcription
                try:
                    temp_dir = os.path.dirname(audio_file)
                    shutil.rmtree(temp_dir)
                except FileNotFoundError:
                    st.warning("Could not clean up temporary files: The directory was already deleted.")
                except Exception as e:
                    st.warning(f"Could not clean up temporary files: {e}")

                if transcription:
                    st.subheader("Transcription Results 📄")
                    st.success("Transcription complete! 🎉")
                    st.markdown("---")
                    st.text_area("Full Transcript", transcription, height=300)
                    
                    st.download_button(
                        label="Download Transcript as a Text File",
                        data=transcription,
                        file_name="youtube_transcript.txt",
                        mime="text/plain"
                    )

                    # Summarize and categorize if transcription is successful
                    summary, category = analyze_transcript(transcription)

                    if summary and category:
                        st.markdown("---")
                        st.subheader("Content Analysis 🔍")
                        st.markdown(f"**Category:** **`{category}`**")
                        st.markdown(f"**Summary:**")
                        st.info(summary)


if __name__ == "__main__":
    main()
