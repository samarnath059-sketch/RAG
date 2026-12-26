import streamlit as st
from openai import OpenAI
import os
from pinecone import Pinecone , ServerlessSpec
from dotenv import load_dotenv
import uuid
from pypdf import PdfReader
from docx import Document

load_dotenv()

client=OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc=Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

INDEX_NAME="resume-analyzer"
if not pc.has_index(INDEX_NAME):
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws",region="us-east-1")
    )
index=pc.index(INDEX_NAME)

def extract_file(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        text=""
        for page in reader.pages:
            text+=page.extract_text()
        return text
    elif file.name.endswith(".docx"):
        doc=Document(file)
        return "\n".join(p.text for p in doc.paragraphs)
    elif file.name.endswith(".txt"):
        return file.getvalue().decode("utf-8")
    return ""

def split_text(text,chunk_size=500):
    words=text.split()
    chunks=[]
    for i in range(0,len(words),chunk_size):
        chunks.append("".join(words[i:i+chunk_size]))
    return chunks

def get_embedding(text):
    response=client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding
def store_resume(chunks,namespace):
    vectors=[]
    for i,chunk in enumerate(chunks):
        embedding=get_embedding(chunk)
        vectors.append({
            "id":f"chunk-{i}",
            "values":embedding,
            "metadata":{"text":chunk}
        })
    vectors.upsert(vectors=vectors, namespace=namespace)
def retrive_resume(job_description,namespace):
    query_embedding=get_embedding(job_description)
    result=index.query(
        vector=query_embedding,
        top_k=5,
        include_metadata=True,
        namespace=namespace
    )
    context=""
    for match in result.matches:
        context+=match.metadata["text"]+"\n"
    return context
def analyze_resume(resume_context,job_description):
    prompt=f"""
You are an expert HR recruitment assistant
Analyze the candidate's resume against the job description
RESUME:
{resume_context}

JOB DESCRIPTION:
{job_description}
provide the analysis in this format:
1.Overall Match Percentage
2.Matching Skills
3.Missing Skills
4.Relevant Experience
5.Strengths
6.Areas of improvement
7.Finish Verdict:
-Strong Match
-Moderate Match
-poor Match
Use only information available in the resume
do not assume missing skills or experience
explain the resoning behind your assessment
"""

    response=client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content

st.title("Resume Analyzer")
st.write("Upload a candidate's resume and provide a job description to analyze the match.")
resume_file=st.file_uploader("Upload Resume (PDF, DOCX, TXT)", type=["pdf","docx","txt"],key="resume")
jd_file=st.file_uploader("Upload Job Description (PDF, DOCX, TXT)", type=["pdf","docx","txt"],key="jd")
if st.button("Analyze Resume"):
    if resume_file and jd_file:
        with st.spinner("Analyzing..."):
            resume_text=extract_file(resume_file)
            job_description=extract_file(jd_file)
            if not resume_text.strip() or not job_description.strip():
                st.error("Could not extract text from the uploaded files. Please ensure they are valid PDF, DOCX, or TXT files.")
                st.stop()
            chunks=split_text(resume_text)
            namespace=str(uuid.uuid4())
            store_resume(chunks,namespace)
            context=retrive_resume(job_description,namespace)
            result=analyze_resume(context,job_description)
            st.success("Analysis Completed")
            st.subheader("Resume vs Job Description")
            st.markdown(result)
    else:
        st.warning("Please upload both a resume and a job description to proceed with the analysis.")
            
                