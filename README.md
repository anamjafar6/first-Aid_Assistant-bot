# First Aid Emergency Assistant

An AI-powered web application that provides step-by-step guidance for common first aid emergencies. The app uses natural language processing and a knowledge base from a first aid manual to deliver clear and structured responses to user queries.

This project was built with **Streamlit** for an interactive interface and integrates **LLMs (via Groq API)** with **Sentence Transformers** for context retrieval.



## Features

* Interactive chat interface for first aid guidance
* Context-aware responses using first aid manual (PDF knowledge base)
* Semantic search with Sentence Transformers and cosine similarity
* Integration with Groq API (LLaMA 3 model) for generating responses
* Step-by-step, clear instructions for emergencies such as:

  * CPR and rescue breathing
  * Bleeding control
  * Burns and scalds
  * Fractures and sprains
  * Choking procedures
  * Poisoning
  * Heart attack signs
  * Snake bites and stings
* Medical disclaimer and educational use only notice



## Tech Stack

* **Streamlit** — Web app framework
* **PyPDF2** — Extracting text from first aid manual
* **sentence-transformers** — Semantic embeddings
* **scikit-learn** — Cosine similarity search
* **NumPy** — Vector operations
* **Groq API** — LLM-powered responses
* **Requests** — API communication



## Installation

1. Clone the repository:

```bash
git clone https://github.com/your-username/first-aid-assistant-bot.git
cd first-aid-assistant-bot
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set up your **Groq API key** in `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_api_key_here"
```

4. Place `First-Aid.pdf` (knowledge base) in the project root directory.

---

## Running the App

```bash
streamlit run app.py
```



## Project Structure

```
first-aid-assistant-bot/
│── app.py                 # Main application
│── requirements.txt       # Dependencies
│── First-Aid.pdf          # First aid manual (knowledge base)
│── .streamlit/secrets.toml # API key configuration
```



## Important Notes

* This tool is for **educational purposes only**.
* It is **not a substitute for professional medical care**.
* In case of real emergencies, **always call emergency services immediately**.



## Feedback & Contributions

Contributions and suggestions are welcome.
If you encounter issues or have ideas for improvement, please open an issue or submit a pull request.
