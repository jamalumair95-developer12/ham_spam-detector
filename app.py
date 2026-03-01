import os
import pickle
import streamlit as st
import numpy as np

# ---------- Paths ------------------------------------------------------------
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_FILE = os.path.join(MODEL_DIR, "spam_model.pkl")

@st.cache_resource
def load_model():
    """Load the trained pipeline from disk. Using caching to avoid reloading."""
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    return model


def preprocess(text: str) -> str:
    """Match the preprocessing used during training."""
    text = text.lower()
    text = "".join(ch for ch in text if ch.isalnum() or ch.isspace())
    return " ".join(text.split())


def predict(text: str):
    """Return prediction label (spam/ham) and confidence score (max prob)."""
    model = load_model()
    cleaned = preprocess(text)
    probs = model.predict_proba([cleaned])[0]
    pred_idx = np.argmax(probs)
    label = "spam" if pred_idx == 1 else "ham"
    confidence = probs[pred_idx]
    return label, confidence


def main():
    # --- UI layout -------------------------------------------------------------
    st.set_page_config(page_title="Spam vs Ham Detector", page_icon="📧")

    # inject custom cyberpunk styling, backgrounds, and animations
    st.markdown(
        """
        <style>
        /* full-screen animated gradient */
        html, body, .stApp {
            height:100%; margin:0; padding:0; background:black; color:#0ff;
            overflow:hidden;
        }
        .stApp > div:nth-child(1) {
            display:flex; flex-direction:column; align-items:center; justify-content:center;
            height:100vh;
        }
        @keyframes bgGradient {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
        .stApp {
            background: linear-gradient(270deg,#000,#0a0f52,#4b00b5,#000);
            background-size:600% 600%; animation:bgGradient 20s ease infinite;
        }
        /* rising neural lines */
        .lines {
            position:fixed; top:0; left:0; width:100%; height:100%; pointer-events:none;
            background: repeating-linear-gradient(45deg, rgba(255,255,255,0.02) 0, rgba(255,255,255,0.02) 1px, transparent 1px, transparent 20px);
            animation: moveLines 10s linear infinite; z-index:0;
        }
        @keyframes moveLines {0%{background-position:0 0}100%{background-position:100px 100px}}
        /* cyberpunk title */
        .cyberpunk-title {
            font-family: 'Segoe UI',sans-serif;
            font-size:3rem; color:#fff;
            text-shadow:0 0 5px #ff00ff,0 0 10px #ff00ff,0 0 20px #00ffff,0 0 30px #00ffff;
        }
        /* glassmorphism for inputs and button */
        textarea, .stButton>button {
            backdrop-filter: blur(10px);
            background: rgba(0,0,0,0.3);
            border:1px solid rgba(255,255,255,0.2);
            border-radius:8px;
            color:#fff;
        }
        textarea {border:1px solid #8f00ff; box-shadow:0 0 8px #8f00ff;}
        .stButton>button {
            background:rgba(0,0,0,0.5); border:2px solid #00ffff;
            box-shadow:0 0 10px #00ffff; transition:all .3s ease;
        }
        .stButton>button:hover {
            box-shadow:0 0 20px #ff00ff,0 0 40px #00ffff;
            background:rgba(0,0,0,0.7);
        }
        .result-box {
            margin-top:1rem; padding:1rem 2rem;
            border:2px solid #00ff00; box-shadow:0 0 10px #00ff00;
            backdrop-filter:blur(10px); background:rgba(0,0,0,0.3);
            border-radius:8px; animation:none;
        }
        .result-box.spam { border-color:red; box-shadow:0 0 10px red; animation:alert 1s infinite; }
        @keyframes alert {0%,100%{box-shadow:0 0 10px red;}50%{box-shadow:0 0 30px red;}}
        </style>
        <div class="lines"></div>
        <canvas id="particle-canvas"></canvas>
        <canvas id="rain"></canvas>
        <script>
        // particle background
        const pc=document.getElementById('particle-canvas');
        const pctx=pc.getContext('2d');
        function resizeP(){pc.width=window.innerWidth;pc.height=window.innerHeight;}
        window.addEventListener('resize',resizeP); resizeP();
        let particles=[];function initP(){for(let i=0;i<200;i++){particles.push({x:Math.random()*pc.width,y:Math.random()*pc.height,r:Math.random()*1.5+0.5,vx:(Math.random()-0.5)*0.2,vy:(Math.random()-0.5)*0.2});}}
        function animP(){pctx.clearRect(0,0,pc.width,pc.height);particles.forEach(p=>{pctx.fillStyle='rgba(0,255,255,0.7)';pctx.beginPath();pctx.arc(p.x,p.y,p.r,0,2*Math.PI);pctx.fill();p.x+=p.vx;p.y+=p.vy;if(p.x<0)p.x=pc.width;if(p.x>pc.width)p.x=0;if(p.y<0)p.y=pc.height;if(p.y>pc.height)p.y=0;});requestAnimationFrame(animP);}initP();animP();
        // matrix rain
        const rc=document.getElementById('rain');
        const rctx=rc.getContext('2d');
        function resizeR(){rc.width=window.innerWidth;rc.height=window.innerHeight;}
        window.addEventListener('resize',resizeR); resizeR();
        const cols=Math.floor(rc.width/20); let drops=[];for(let i=0;i<cols;i++)drops[i]=1;
        function drawRain(){rctx.fillStyle='rgba(0,0,0,0.05)';rctx.fillRect(0,0,rc.width,rc.height);
            rctx.fillStyle='#0f0';rctx.font='15px monospace';
            for(let i=0;i<cols;i++){const text='01'.charAt(Math.floor(Math.random()*2));rctx.fillText(text,i*20,drops[i]*20);
                if(drops[i]*20>rc.height && Math.random()>0.975) drops[i]=0; drops[i]++; }
        }
        setInterval(drawRain,33);
        </script>
        """,
        unsafe_allow_html=True,
    )

    # header text
    st.markdown("<h1 class='cyberpunk-title'>📨 Spam vs Ham AI Sentinel</h1>", unsafe_allow_html=True)
    st.markdown("<p>Enter a message below to let the cyber defense system classify it.</p>", unsafe_allow_html=True)

    user_input = st.text_area("Message", height=150)

    if st.button("Predict"):
        if not user_input.strip():
            st.warning("Please enter some text first.")
        else:
            label, conf = predict(user_input)
            # display a custom styled result box
            def render_result(lab, confidence):
                cls = "result-box spam" if lab == "spam" else "result-box ham"
                color = "#ff3333" if lab == "spam" else "#0ff"
                text = "SPAM DETECTED" if lab == "spam" else "HAM (not spam)"
                html = f"<div class=\"{cls}\"><span style=\"color:{color};font-size:1.3rem;font-weight:bold;\">{text} (confidence: {confidence:.2f})</span></div>"
                st.markdown(html, unsafe_allow_html=True)
            render_result(label, conf)


if __name__ == "__main__":
    main()
