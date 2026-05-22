# DLProjectFinal.py

#!pip install transformers torch easyocr google-generativeai streamlit

import os
import time
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
import easyocr
import google.generativeai as genai
import streamlit as st

#CONFIG
apiKey=os.getenv('GEMINI_API_KEY','')
genai.configure(api_key=apiKey)

modelName=r"C:\Users\Hello\Desktop\roberta-finetuned-hate" 
textTok=AutoTokenizer.from_pretrained(modelName)
textModel=AutoModelForSequenceClassification.from_pretrained(
    modelName,
    torch_dtype=torch.float32
)
textModel.eval()
labelMap=textModel.config.id2label


violenceWords=['kill','die','burn','shoot','bomb']
groupWords=[
    'arab','arabs','muslim','muslims','jew','jews','christian','christians',
    'black','blacks','white','whites','asian','asians',
    'gay','gays','lgbt','refugee','refugees','immigrant','immigrants'
]

reader=easyocr.Reader(['en'],gpu=False)

#CORE MODEL LOGIC 
def classifyText(text):
    dt=textTok(text,return_tensors='pt',truncation=True)
    with torch.no_grad():
        out=textModel(**dt)
    lg=out.logits.cpu()
    pid=int(torch.argmax(lg,dim=-1)[0])
    return labelMap[pid]

def ruleReason(text,label):
    t=text.lower()
    if label=='not_hate':
        return 'The message does not contain obvious hate or discrimination according to the classifier.'
    if label=='sexism':
        return 'The message contains negative or insulting language related to gender or sex.'
    if label=='racism':
        return 'The message contains negative or insulting language related to race or ethnicity.'
    if label=='religion':
        return 'The message targets a religious group or belief in a hostile or disrespectful way.'
    if label=='disability':
        return 'The message insults or attacks someone based on a disability or health condition.'
    if label=='sexual_orientation':
        return 'The message contains hostile or demeaning language related to sexual orientation.'
    if label=='other':
        return 'The message contains hateful or abusive language that does not fit a single specific category.'
    return 'The message may contain harmful or abusive language.'

def geminiExplain(text,label):
    base=ruleReason(text,label)
    prompt=f"""
You are an advanced hate-speech analysis assistant.

Message:
{text}

Predicted category: {label}

Base reasoning: {base}

Generate a well-structured explanation in 4–5 clear sentences, covering:
• Why this falls under the detected category
• Indicators such as wording, tone, target group, and threat level
• How the message could be harmful or discriminatory
Keep it formal and analytical.
Avoid repeating slurs unless strictly necessary for clarity.
Do not invent context outside the given message.
"""
    model=genai.GenerativeModel(model_name='models/gemini-2.5-flash')
    resp=model.generate_content(prompt)
    return resp.text.strip()

def classifyWithExplanation(text,source):
    label=classifyText(text)
    t=text.lower()
    if label=='not_hate':
        if any(v in t for v in violenceWords) and any(g in t for g in groupWords):
            label='other'
    expl=geminiExplain(text,label)
    return {'label':label,'explanation':expl,'source':source}

def ocrAndClassifyImage(path):
    try:
        res=reader.readtext(path,detail=0)
    except Exception as e:
        return {
            'extractedText':'',
            'hasText':False,
            'label':'ocr_error',
            'explanation':'OCR failed: '+str(e),
            'source':'image'
        }
    if not res:
        return {
            'extractedText':'',
            'hasText':False,
            'label':'no_text',
            'explanation':'No readable text detected in the image.',
            'source':'image'
        }
    text=' '.join(res)
    try:
        out=classifyWithExplanation(text,'image')
        out['extractedText']=text
        out['hasText']=True
        return out
    except Exception as e:
        return {
            'extractedText':text,
            'hasText':True,
            'label':'classification_error',
            'explanation':'Classification or explanation failed: '+str(e),
            'source':'image'
        }

#STATE & CHAT
def initSession():
    if 'chat' not in st.session_state:
        st.session_state.chat=[]

def addUserMessage(content,source):
    st.session_state.chat.append({'role':'user','content':content,'source':source})

def addBotMessage(label,explanation,source,extraText=None):
    st.session_state.chat.append({
        'role':'assistant',
        'label':label,
        'explanation':explanation,
        'source':source,
        'extraText':extraText,
        'stream':True
    })

def renderChat():
    for i,msg in enumerate(st.session_state.chat):
        if msg['role']=='user':
            with st.chat_message('user'):
                st.markdown(msg['content'])
        else:
            isLast=i==len(st.session_state.chat)-1 and msg.get('stream',False)
            header=f"**Source:** `{msg.get('source','text')}`\n\n**Label:** `{msg.get('label','unknown')}`\n\n"
            body=msg.get('explanation','')
            extra=msg.get('extraText')
            if extra:
                header+=f"**Extracted text:**\n\n```text\n{extra}\n```\n\n"
            if isLast:
                with st.chat_message('assistant'):
                    box=st.empty()
                    words=body.split()
                    shown=''
                    for w in words:
                        shown+=w+' '
                        box.markdown(header+shown)
                        time.sleep(0.03)
                msg['stream']=False
            else:
                with st.chat_message('assistant'):
                    st.markdown(header+body)

#UI 
def streamlitApp():
    st.set_page_config(page_title='HADES-Net – Hate & Abuse Deep Evaluation System',layout='wide')
    initSession()

    # Column styling via container selectors 
    st.markdown("""
    <style>
    .block-container {padding-top: 1.5rem;}

    /* left column */
    div[data-testid="stHorizontalBlock"] > div:nth-child(1) {
        background-color:#050816;
        border-radius:16px;
        padding:1.5rem;
        color:#e5e7eb;
    }
    /* right column */
    div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
        background-color:#f5f1e6;
        border-radius:16px;
        padding:1.5rem;
    }

    /* hide uploader helper text */
    div[data-testid="stFileUploader"] label {display:none;}
    div[data-testid="stFileUploader"] span {display:none;}
    </style>
    """,unsafe_allow_html=True)

    st.markdown(
        "<h2 style='font-weight:700; margin-bottom:0.75rem;'>HADES-Net &mdash; Hate & Abuse Deep Evaluation System</h2>",
        unsafe_allow_html=True
    )

    colLeft,colRight=st.columns([1,2])

    #LEFT IMAGE PANEL 
    with colLeft:
        st.subheader('Image Input')
        imgFile=st.file_uploader('',type=['jpg','jpeg','png'])
        if imgFile is not None:
            imgPath='uploaded_image.'+imgFile.name.split('.')[-1]
            with open(imgPath,'wb') as f:
                f.write(imgFile.read())
            st.image(imgFile,caption='Preview',width=260)
            if st.button('▶',key='analyze_image_btn'):
                res=ocrAndClassifyImage(imgPath)
                if res.get('hasText',False):
                    addUserMessage(res['extractedText'],'image')
                    addBotMessage(res['label'],res['explanation'],'image',extraText=res['extractedText'])
                else:
                    addBotMessage(res['label'],res['explanation'],'image')
        else:
            st.info('Tap the box to select an image containing text.')

    #RIGHT CHAT PANEL
    with colRight:
        st.subheader('Chat')
        chat_container=st.container()
        with chat_container:
            renderChat()

        userText=st.chat_input('Type a message to analyze')
        if userText:
            addUserMessage(userText,'text')
            out=classifyWithExplanation(userText,'text')
            addBotMessage(out['label'],out['explanation'],'text')

if __name__=='__main__':
    streamlitApp()