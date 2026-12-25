# Mizan (Constitution Edition) - VS Code mein chalane ke steps

Is version mein koi API, key ya internet ki zaroorat nahi. Sab kuch aap ke apne dataset (data/constitution.json) se chalta hai.

## Step 1: Folder kholein
1. Zip ko Extract karein (jaise Desktop par `mizan_constitution`).
2. VS Code kholein: File > Open Folder > `mizan_constitution`.
3. Terminal kholein: Terminal > New Terminal (PowerShell).

## Step 2: Virtual environment (sirf pehli baar)
    python -m venv venv
    venv\Scripts\activate
Agar "running scripts is disabled" aaye to ye chalayein, phir dobara activate karein:
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

## Step 3: Libraries install
    pip install -r requirements.txt

## Step 4: "Training" (search index banana)
    python build_index.py
Kuch seconds mein "Index built" likha aayega. (Dataset badalne par ye dobara chalayein.)

## Step 5: App chalayein
    streamlit run legal_agent_team.py
Browser khud khulega (http://localhost:8501).

## Istemal
- "Ask a Question": bina document ke Constitution se sawal poochein (e.g. "What are the rights of an arrested person?", "What is Article 25?").
- Baaki 4 modes (Contract Review, Legal Research, Risk Assessment, Compliance Check) ke liye PDF upload karein (text wali PDF, scan nahi).

## Naye features (aam insan aur wakeel dono ke liye)
- English / Roman Urdu toggle: jawab aasaan alfaaz mein, phir Constitution ka asal matn.
- "Aap kya kar sakte hain" wali practical tips.
- Contract Review: ek nazar mein rating, ahem maloomat (parties, raqam, muddat, tareekhein), shiq-ba-shiq asaan wazahat, khatray aur tajaweez.
- plain_language.py mein asaan wazahatein aap khud barha sakte hain (har article ke liye ek line add karein).

## Smart explanation (optional, free, offline): Ollama
Bina Ollama ke app article-wari aasaan wazahat deta hai. Zyada qudrati, sawal-ke-mutabiq likha hua jawab chahiye to:
1. https://ollama.com se Ollama install karein (Windows).
2. Naya terminal kholein: `ollama pull llama3.1:8b` (taqreeban 5 GB; kam RAM ho to `ollama pull llama3.2:3b`).
3. Ollama chalta rahe (taskbar mein icon), browser mein `http://localhost:11434` kholein: "Ollama is running" likha aana chahiye. Phir `streamlit run legal_agent_team.py`.
4. Sawal box ke neeche "Write answer with local AI" toggle ON (default) hoga. Ab har sawal par model jawab LIKHTA hai (lafz-ba-lafz aate hain, streaming), aur neeche exact articles + built-in wazahat dikhte hain. Toggle OFF karein to sirf built-in jawab.
- Agar sawal Constitution se bahar ho (mausam, cricket, waghaira) to model ko bulaya hi nahi jata: app saaf keh deta hai ke sirf Constitution ke baare mein jawab deta hai.
- Model sirf mil-ne wale articles ke matn se likhta hai. Agar woh koi aisa article cite kare jo diya hi nahi gaya, to jawab radd ho kar built-in wazahat dikhai jati hai.
- Raftar: NVIDIA GPU ho to 3-10 second; sirf CPU par 8B model ko 30 second se 3 minute lag sakte hain, 3B model ko 15-60 second. Pehli dafa model load hone mein 10-30 second alag lagte hain. Tez karne ke liye: `ollama pull llama3.2:3b`, baqi heavy apps band karein, aur PowerShell mein `setx OLLAMA_KEEP_ALIVE 30m` (model memory mein rahe). Model badalne ke liye: `set MIZAN_MODEL=llama3.2:3b`.
- Yeh hissa nakli (mock) streaming server par test hua hai; asli model par aap ke computer par pehli dafa chalega. Roman Urdu mein chhote models kamzor ho sakte hain.

## Landmark cases aur naye qawaneen jodna
- data/cases.json mein 16 chuninda constitutional muqaddamat hain (har ek ke sath source link). "Which case allowed public interest litigation?" jaise sawal par yeh aate hain.
- Koi bhi qanoon ya faisla (PDF/TXT) jodne ke liye (sirf woh text jo istemal karne ki ijazat ho, jaise sarkari ya adalati website):
      python add_source.py "C:\\path\\Contract_Act_1872.pdf" "Contract Act, 1872"
      python build_index.py
  Phir app us qanoon se bhi jawab dega (mutalliq sawalon par).
- Case ka citation 'to be verified' likha ho to law report se confirm karein.

## Files
- data/constitution.json : poora dataset (307 articles, Preamble, Annex, 5 Schedules)
- parse_constitution.py  : PDF-text se JSON banane ka code (`python parse_constitution.py DataSet.txt data/constitution.json`)
- plain_language.py      : aasaan alfaaz wali wazahatein (English + Roman Urdu)
- cases.json (data/)      : landmark cases
- add_source.py          : naya qanoon/faisla jodne ka tool
- llm.py                 : optional local AI (Ollama) explainer
- build_index.py         : index banata hai
- local_engine.py        : backend (search + 4 agents, bina API)
- legal_agent_team.py    : frontend (wahi Mizan design)
- styles.css, .streamlit/config.toml : design (pehle jaisa)

## Zaroori baat (viva ke liye)
Ye "training" asal mein indexing + retrieval hai (TF-IDF search), neural network training nahi. Jawab seedha Constitution ke text se quote hote hain, isliye galat article gharhne ka khatra kam hai. Ye legal advice nahi hai.


## Pakistan Penal Code (PPC) pehle se shamil hai
- `data/sources/Pakistan_Penal_Code.json` mein 637 sections hain, official Pakistan Code (pakistancode.gov.pk) ki PDF se, jis par "Dated: 30-11-2025" likha hai. Is mein 2016 aur baad ki tarameem (jaise 376A, 377B, 302 ka fasad-fil-arz proviso) shamil hain.
- Dobara banana ho: PDF/TXT `const_app` folder mein rakhein, venv ON karke
  `python add_source.py "Pakistan_Penal_Code.pdf" "Pakistan Penal Code"` phir `python build_index.py`.
- Hadd: kuch footnote ke alfaaz kabhi kabhi section ke text mein reh sakte hain, aur asli faisle ke liye hamesha official Pakistan Code dekhein. Jo qanoon 30-11-2025 ke baad badla ho wo is mein nahi.
- Code of Criminal Procedure (bail, FIR) aur doosre qawaneen abhi nahi hain, un par app saaf keh deta hai ke woh loaded texts mein nahi.

## Code of Criminal Procedure 1898 (CrPC) bhi shamil hai
- `data/sources/Code_of_Criminal_Procedure.json`: 511 sections, official Pakistan Code ki PDF se (jis par "Dated: 10-06-2026" likha hai). Bail (s.496-498), FIR (s.154), giraftari (s.54), remand (s.167), challan (s.173), compounding (s.345), appeal waghaira ke sawal ab is se jawab dete hain.
- Hadd: Schedules (jadwal) aur forms is mein shamil nahi. Jo sections repealed/omitted hain, wo dataset mein nahi.
- Naye qawaneen isi tarah jodein: `python add_source.py "file.pdf" "Law ka naam"` phir `python build_index.py`.
