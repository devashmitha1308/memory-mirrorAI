"""
Generates two distinct, Expo-ready PDFs for MemoryMirror AI (SparkX 3.0):
1. MemoryMirror_AI_Gauri_Dwivedi_Leader_Guide.pdf
2. MemoryMirror_AI_Devashmitha_Reddy_Member_Guide.pdf
"""

import os
import shutil
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    HRFlowable,
)
from reportlab.pdfgen import canvas


class GauriNumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        if self._pageNumber > 1:
            self.drawString(50, 752, "SPARKX 3.0 EXPO | MemoryMirror AI — Team Leader Playbook")
            self.drawRightString(612 - 50, 752, "Gauri Dwivedi (Team Leader)")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(50, 746, 612 - 50, 746)

        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawString(50, 34, "Role 1: Problem, Concept, EWC Theory, Industry Impact, Advisor & Compliance")
        self.drawRightString(612 - 50, 34, page_str)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(50, 44, 612 - 50, 44)
        self.restoreState()


class DevaNumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        if self._pageNumber > 1:
            self.drawString(50, 752, "SPARKX 3.0 EXPO | MemoryMirror AI — Technical Lead Playbook")
            self.drawRightString(612 - 50, 752, "Nuka Devashmitha Reddy (Technical Lead)")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(50, 746, 612 - 50, 746)

        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawString(50, 34, "Role 2: Live Working Demo, Interactive Input Testing, Replay Buffer & Cloud")
        self.drawRightString(612 - 50, 34, page_str)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(50, 44, 612 - 50, 44)
        self.restoreState()


def get_styles():
    styles = getSampleStyleSheet()
    primary = colors.HexColor("#0f172a")
    blue = colors.HexColor("#0284c7")
    purple = colors.HexColor("#6d28d9")
    green = colors.HexColor("#047857")
    dark = colors.HexColor("#1e293b")

    return {
        "title": ParagraphStyle("DocTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=primary),
        "subtitle": ParagraphStyle("DocSub", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=blue),
        "h1": ParagraphStyle("H1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=primary, spaceBefore=10, spaceAfter=4),
        "h2": ParagraphStyle("H2", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13.5, textColor=purple, spaceBefore=7, spaceAfter=2),
        "h2_green": ParagraphStyle("H2G", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13.5, textColor=green, spaceBefore=7, spaceAfter=2),
        "body": ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9, leading=13, textColor=dark, spaceAfter=4),
        "script": ParagraphStyle("Script", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=9, leading=13.5, textColor=colors.HexColor("#0f172a"), spaceAfter=5),
        "th": ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white),
        "td": ParagraphStyle("TD", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, leading=11.5, textColor=dark),
        "td_bold": ParagraphStyle("TDBold", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.2, leading=11.5, textColor=dark),
    }


def style_table(tbl):
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tbl


# =============================================================================
# 1. GAURI DWIVEDI'S EXPO PDF (TEAM LEADER)
# =============================================================================
def build_gauri_pdf(filename="MemoryMirror_AI_Gauri_Dwivedi_Leader_Guide.pdf"):
    doc = SimpleDocTemplate(filename, pagesize=letter, leftMargin=50, rightMargin=50, topMargin=50, bottomMargin=50)
    st = get_styles()
    story = []

    story.append(Paragraph("SPARKX 3.0 EXPO PRESENTATION PLAYBOOK (PARTNER 1 OF 2)", st["subtitle"]))
    story.append(Spacer(1, 2))
    story.append(Paragraph("MEMORYMIRROR AI — GAURI'S EXPO GUIDE", st["title"]))
    story.append(Paragraph("Prepared Exclusively for: <b>GAURI DWIVEDI (Team Leader)</b>", st["subtitle"]))
    story.append(Spacer(1, 3))
    story.append(Paragraph("<i>“Teach AI Something New, Without Making It Forget the Old.”</i>", st["body"]))
    story.append(Spacer(1, 5))

    meta_data = [
        [Paragraph("<b>Your Expo Role:</b> Opening Pitch, Core Problem, EWC Math, Industry Impact, AI Advisor & Official Certificate", st["td"]),
         Paragraph("<b>Teammate (Partner 2):</b> Nuka Devashmitha Reddy (Live Working Model, Inputs, Replay Buffer & Cloud)", st["td"])],
        [Paragraph("<b>Live App Link:</b> <font color='#0284c7'>https://memory-mirror-ai.onrender.com</font>", st["td"]),
         Paragraph("<b>Your Speaking Tabs:</b> Tab 1 (Analysis), Tab 5 (AI Advisor & Certificate), Tab 6 (Brief & Export)", st["td"])],
    ]
    t = Table(meta_data, colWidths=[256, 256])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#93c5fd")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bfdbfe")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 8))

    # 1. Expo Handoff Plan (Who Speaks When)
    story.append(Paragraph("1. Expo Stall Teamwork Plan (Who Explains What — Zero Overlap!)", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0284c7"), spaceAfter=5))
    handoff_rows = [
        [Paragraph("Expo Flow", st["th"]), Paragraph("Who Speaks", st["th"]), Paragraph("What You Do on Screen & Say", st["th"])],
        [
            Paragraph("<b>Minute 0:00 – 1:15</b><br/>Hook & Problem", st["td_bold"]),
            Paragraph("<b>GAURI (You)</b>", st["td_bold"]),
            Paragraph("Start the pitch! Explain <b>Catastrophic Forgetting</b> using the Hospital (Pneumonia → COVID-19) & Pianist analogy. Introduce MemoryMirror AI.", st["td"]),
        ],
        [
            Paragraph("<b>Minute 1:15 – 3:00</b><br/>Live Working Demo", st["td_bold"]),
            Paragraph("<b>DEVASHMITHA</b>", st["td_bold"]),
            Paragraph("Takes over laptop/Tab 0! Enters live numbers / loads sample dataset, shows Standard AI dropping <b>98% → 0%</b> & misclassifying Task 1 while MemoryMirror preserves <b>98%</b>.", st["td"]),
        ],
        [
            Paragraph("<b>Minute 3:00 – 4:15</b><br/>EWC, Advisor & Cert", st["td_bold"]),
            Paragraph("<b>GAURI (You)</b>", st["td_bold"]),
            Paragraph("Takes back control on <b>Tab 1 & Tab 5</b>! Explains EWC Fisher stiffness (<b>λ</b>), Forgetting Alerts, Health Index Grade, and Official ISO/EU AI Act Compliance Certificate.", st["td"]),
        ],
        [
            Paragraph("<b>Minute 4:15 – 5:00</b><br/>Judge Live Q&A", st["td_bold"]),
            Paragraph("<b>BOTH</b>", st["td_bold"]),
            Paragraph("<b>Gauri</b> answers Math, EWC, Metrics & Real-World AI Safety questions. <b>Devashmitha</b> answers Code, Datasets, Replay Buffer & Cloud Deployment questions.", st["td"]),
        ],
    ]
    story.append(style_table(Table(handoff_rows, colWidths=[95, 85, 332])))
    story.append(Spacer(1, 8))

    # 2. What YOU Explain (Gauri's 4 Topics)
    story.append(Paragraph("2. Your 4 Core Modules to Explain Simply to Judges", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0284c7"), spaceAfter=5))
    g_modules = [
        [Paragraph("Your Topic", st["th"]), Paragraph("What It Actually Does in Our Project", st["th"]), Paragraph("Easy 1-Line Judge Explanation", st["th"])],
        [
            Paragraph("<b>1. The Problem:<br/>Catastrophic Forgetting</b>", st["td_bold"]),
            Paragraph("When a normal neural network learns Task 2, its weights update blindly and erase Task 1 knowledge (we saw accuracy drop 98% → 0% in real testing).", st["td"]),
            Paragraph("<i>'If a doctor learns how to treat COVID-19 and suddenly forgets how to read a Pneumonia X-ray, that AI is unsafe. That is Catastrophic Forgetting.'</i>", st["td"]),
        ],
        [
            Paragraph("<b>2. Elastic Weight Consolidation (EWC)</b>", st["td_bold"]),
            Paragraph("Computes the diagonal Fisher Information Matrix <b>F<sub>i</sub></b> after Task 1 and adds penalty <b>(λ/2) Σ F<sub>i</sub>(θ<sub>i</sub> - θ<sub>i</sub>*)²</b> so critical weights cannot drift.", st["td"]),
            Paragraph("<i>'EWC attaches invisible stiff springs to important neurons from Task 1 so Task 2 can learn on free neurons without overwriting old knowledge.'</i>", st["td"]),
        ],
        [
            Paragraph("<b>3. Automated Audit & Metrics (Tab 1)</b>", st["td_bold"]),
            Paragraph("Builds matrix <b>R<sub>i,j</sub></b> after every single task, calculates Forgetting <b>f<sub>j</sub><sup>k</sup> = max R<sub>l,j</sub> - R<sub>k,j</sub></b>, Backward Transfer (BWT), and fires CRITICAL/WARNING alerts.", st["td"]),
            Paragraph("<i>'Normal AI is only tested at the end. MemoryMirror mirrors back to every old task after every update and sounds an instant alert if any memory drops.'</i>", st["td"]),
        ],
        [
            Paragraph("<b>4. AI Advisor & Compliance (Tab 5)</b>", st["td_bold"]),
            Paragraph("Calculates Continual Health Index (0–100, Grade A+ to F), diagnoses Plasticity vs Stability, and prints an ISO/IEC 42001 & EU AI Act Compliance Certificate.", st["td"]),
            Paragraph("<i>'It tells engineers exactly how to fix forgetting (like raising λ), AND generates a safety audit certificate hospitals & banks need for AI compliance.'</i>", st["td"]),
        ],
    ]
    story.append(style_table(Table(g_modules, colWidths=[110, 195, 207])))
    story.append(Spacer(1, 6))

    story.append(PageBreak())

    # 3. What is Used vs NOT Used (So Judges Respect Honest Engineering)
    story.append(Paragraph("3. Scope Clarity: What We Used vs. What We Deliberately Avoided", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0284c7"), spaceAfter=5))
    scope_rows = [
        [Paragraph("Area", st["th"]), Paragraph("What We Used", st["th"]), Paragraph("What We Did NOT Use (And Why)", st["th"])],
        [
            Paragraph("<b>Learning Method</b>", st["td_bold"]),
            Paragraph("EWC (Fisher Information) + Episodic Experience Replay + Joint Oracle Benchmark.", st["td"]),
            Paragraph("<b>Full Retraining from Scratch:</b> Not used because re-reading terabytes of historical data daily is slow, expensive, and wastes energy.", st["td"]),
        ],
        [
            Paragraph("<b>Importance Math</b>", st["td_bold"]),
            Paragraph("Diagonal Fisher Information Matrix — scales linearly <b>O(P)</b> with network weights.", st["td"]),
            Paragraph("<b>Full Hessian Matrix:</b> Not used because storing <b>O(P²)</b> pairwise values crashes RAM in real-time apps.", st["td"]),
        ],
        [
            Paragraph("<b>Real-World Scenarios</b>", st["td_bold"]),
            Paragraph("Healthcare (Pneumonia → COVID-19), Self-Driving (Sun → Rain → Fog), FinTech Fraud, plus custom CSV sensor streams.", st["td"]),
            Paragraph("<b>Static Mock Screenshots:</b> Everything runs live calculations in Python during the demo so judges can test any number.", st["td"]),
        ],
    ]
    story.append(style_table(Table(scope_rows, colWidths=[100, 195, 217])))
    story.append(Spacer(1, 8))

    # 4. Exact Word-for-Word Speaking Script for Gauri
    story.append(Paragraph("4. Gauri's Exact Speaking Script (Ready to Read / Memorize)", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0284c7"), spaceAfter=5))

    story.append(Paragraph("PART A — YOUR OPENING AT THE EXPO STALL (~1 min 15 sec)", st["h2"]))
    story.append(Paragraph(
        "<i>“Good morning respected judges! Imagine a hospital AI trained to detect Pneumonia from chest scans. "
        "Next month, a new disease like COVID-19 arrives and we update the AI. Shockingly, once it learns COVID-19, "
        "standard AI overwrites its old neural weights and <b>forgets how to detect Pneumonia!</b> "
        "Just like a pianist who learns violin and forgets piano completely — in ML this is called <b>Catastrophic Forgetting</b>.<br/><br/>"
        "To solve this, my teammate Devashmitha and I built <b>MemoryMirror AI</b> — our motto is: "
        "<b>‘Teach AI Something New, Without Making It Forget the Old.’</b><br/><br/>"
        "Normally, engineers test AI only once at the end. MemoryMirror AI acts like a mirror after every update: "
        "every time the AI learns a new task, it audits old tasks and shields vital weights.<br/>"
        "Now Devashmitha will show you our <b>live working model</b> where you can even enter values yourself and watch the output!”</i>",
        st["script"],
    ))

    story.append(Paragraph("PART B — YOUR CLOSING & SOLUTION WALKTHROUGH (Switch to Tab 1 & Tab 5, ~1 min 15 sec)", st["h2"]))
    story.append(Paragraph(
        "<i>“Thank you Devashmitha! Judges, let me explain the math behind what just saved that model's memory. "
        "First, in <b>Tab 1 (Retention Analysis)</b>, we compute the Evaluation Matrix R and measure exact Forgetting Drop and Backward Transfer. "
        "Whenever memory drops below threshold, it automatically triggers a Critical Forgetting Alert.<br/><br/>"
        "Second, our <b>Elastic Weight Consolidation (EWC)</b> engine computes the Fisher Information Matrix — finding which synaptic connections "
        "were crucial for Task 1 and locking them with stiffness <b>λ</b> so Task 2 learns on spare neurons without erasing the past.<br/><br/>"
        "Finally, in <b>Tab 5 (AI Advisor & Certificate)</b>, our Continual Health Index scores the model from 0 to 100, prescribes exact fixes, "
        "and generates an audit-ready <b>ISO/IEC 42001 & EU AI Act Compliance Certificate</b> for Healthcare, Self-Driving, and FinTech teams. "
        "We would love to answer your questions!”</i>",
        st["script"],
    ))

    # 5. Gauri's Quick Judge Q&A
    story.append(Paragraph("5. Top Judge Questions for Gauri (Rapid Cheat Sheet)", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#0284c7"), spaceAfter=5))
    qas = [
        ("Q1: Why not just save all old data and retrain from zero every week?",
         "<b>Answer:</b> 'Retraining on terabytes of old hospital or self-driving fleet data every week costs huge GPU money, causes downtime, and breaks privacy rules when old raw patient files must be deleted. EWC protects memories using zero raw patient files!'"),
        ("Q2: What does the slider 'EWC Stiffness (λ)' actually change?",
         "<b>Answer:</b> 'λ controls the Plasticity-Stability balance. If λ=0, the model forgets old tasks fast. As we raise λ (e.g., 1000–1200), vital old synapses stiffen like steel springs while unused synapses stay flexible to learn new tasks.'"),
        ("Q3: Who benefits most from MemoryMirror AI?",
         "<b>Answer:</b> 'Healthcare diagnostics (adding new diseases), Autonomous Vehicles (day → night → snow perception), and FinTech Fraud AI (new scam patterns), where forgetting yesterday's rule is dangerous or illegal.'"),
    ]
    for q, a in qas:
        story.append(Paragraph(f"<b>{q}</b>", st["h2"]))
        story.append(Paragraph(a, st["body"]))

    doc.build(story, canvasmaker=GauriNumberedCanvas)
    print(f"[SUCCESS] Gauri Expo PDF built: {filename}")


# =============================================================================
# 2. DEVASHMITHA REDDY'S EXPO PDF (TECHNICAL LEAD)
# =============================================================================
def build_devashmitha_pdf(filename="MemoryMirror_AI_Devashmitha_Reddy_Member_Guide.pdf"):
    doc = SimpleDocTemplate(filename, pagesize=letter, leftMargin=50, rightMargin=50, topMargin=50, bottomMargin=50)
    st = get_styles()
    story = []

    story.append(Paragraph("SPARKX 3.0 EXPO PRESENTATION PLAYBOOK (PARTNER 2 OF 2)", st["subtitle"]))
    story.append(Spacer(1, 2))
    story.append(Paragraph("MEMORYMIRROR AI — DEVASHMITHA'S EXPO GUIDE", st["title"]))
    story.append(Paragraph("Prepared Exclusively for: <b>NUKA DEVASHMITHA REDDY (Technical Lead)</b>", st["subtitle"]))
    story.append(Spacer(1, 3))
    story.append(Paragraph("<i>“Teach AI Something New, Without Making It Forget the Old.”</i>", st["body"]))
    story.append(Spacer(1, 5))

    meta_data = [
        [Paragraph("<b>Your Expo Role:</b> Live Working Model Demo, Custom Value Inputs, Replay Buffer, Neural Network & Cloud", st["td"]),
         Paragraph("<b>Teammate (Partner 1):</b> Gauri Dwivedi (Problem Hook, EWC Math, Industry Impact & AI Advisor)", st["td"])],
        [Paragraph("<b>Live Local / Cloud Links:</b> <font color='#0284c7'>localhost:8501</font> | <font color='#0284c7'>memory-mirror-ai.onrender.com</font>", st["td"]),
         Paragraph("<b>Your Speaking Tabs:</b> Tab 0 (Live Working Model), Tab 2 (Noise Test), Tab 3 (Benchmark), Tab 4 (Brain Network)", st["td"])],
    ]
    t = Table(meta_data, colWidths=[256, 256])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#6ee7b7")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#a7f3d0")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 8))

    # 1. Expo Handoff Plan
    story.append(Paragraph("1. Expo Stall Teamwork Plan (Exact Order of Demo & Speech)", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#047857"), spaceAfter=5))
    handoff_rows = [
        [Paragraph("Expo Flow", st["th"]), Paragraph("Who Leads", st["th"]), Paragraph("What Happens Live at the Table", st["th"])],
        [
            Paragraph("<b>Minute 0:00 – 1:15</b><br/>Hook & Problem", st["td_bold"]),
            Paragraph("<b>GAURI</b>", st["td_bold"]),
            Paragraph("Gauri explains Catastrophic Forgetting & hands the mic/laptop to you: <i>'Now Devashmitha will show our live working model!'</i>", st["td"]),
        ],
        [
            Paragraph("<b>Minute 1:15 – 3:00</b><br/>Live Value Demo", st["td_bold"]),
            Paragraph("<b>DEVASHMITHA (You)</b>", st["td_bold"]),
            Paragraph("Keep <b>Tab 0</b> open! Show <b>98% → 0%</b> drop vs <b>98% saved</b>. Click <b>📌 Load TaskA_Normal_State</b>, change a number, show wrong Naive output vs exact MemoryMirror output, and test <b>Teach Live</b>!", st["td"]),
        ],
        [
            Paragraph("<b>Minute 3:00 – 4:15</b><br/>EWC & Certificate", st["td_bold"]),
            Paragraph("<b>GAURI</b>", st["td_bold"]),
            Paragraph("You click <b>Tab 1 & Tab 5</b> for Gauri while she explains EWC Fisher stiffness, Health Score (0–100), and Compliance Certificate.", st["td"]),
        ],
        [
            Paragraph("<b>Minute 4:15 – 5:00</b><br/>Judge Live Q&A", st["td_bold"]),
            Paragraph("<b>BOTH</b>", st["td_bold"]),
            Paragraph("If a judge asks <i>'Enter my own numbers'</i> or <i>'How is this coded/hosted?'</i> — YOU handle Tab 0, CSV Upload, Replay Buffer, Brain Network & Cloud.", st["td"]),
        ],
    ]
    story.append(style_table(Table(handoff_rows, colWidths=[95, 95, 322])))
    story.append(Spacer(1, 8))

    # 2. What YOU Built & Explain (Devashmitha's Modules)
    story.append(Paragraph("2. Your 4 Core Engineering Modules to Explain Simply", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#047857"), spaceAfter=5))
    d_modules = [
        [Paragraph("Your Module", st["th"]), Paragraph("Technical Reality in Code", st["th"]), Paragraph("Easy 1-Line Judge Explanation", st["th"])],
        [
            Paragraph("<b>1. Live Working Model<br/>(Tab 0 & datasets.py)</b>", st["td_bold"]),
            Paragraph("Interactive <code>st.data_editor</code> table, custom CSV uploader (<code>create_from_csv</code>), and raw feature normalization + live input boxes.", st["td"]),
            Paragraph("<i>'This is not static slides — judges can type custom sensor numbers, add new table rows, or upload any CSV and watch outputs change live!'</i>", st["td"]),
        ],
        [
            Paragraph("<b>2. ContinualMLP Engine<br/>(engine.py)</b>", st["td_bold"]),
            Paragraph("Custom vectorized Multi-Layer Perceptron with He initialization, ReLU, Adam optimizer, exact backprop gradients, and Frobenius weight drift tracking.", st["td"]),
            Paragraph("<i>'I engineered a fast neural network engine from mathematical first principles so training & predictions happen in under 1 second on CPU!'</i>", st["td"]),
        ],
        [
            Paragraph("<b>3. Experience Replay<br/>(strategies/replay.py)</b>", st["td_bold"]),
            Paragraph("Maintains a bounded reservoir buffer (~40–50 exemplars per task) and interleaves past prototypes + new samples during training.", st["td"]),
            Paragraph("<i>'Like human flashcard revision: saving just a tiny balanced sample from old tasks keeps accuracy around 96%–98% even after new tasks arrive.'</i>", st["td"]),
        ],
        [
            Paragraph("<b>4. Multi-Tab Visuals &<br/>24/7 Cloud Hosting</b>", st["td_bold"]),
            Paragraph("Plotly timelines, heatmaps, Tab 2 Noise Perturbation Inference, Tab 4 2D Synaptic Brain Graph, unit tests (4/4 pass), Render Cloud + auto keep-alive.", st["td"]),
            Paragraph("<i>'Everything is live on Render cloud with automated GitHub CI/CD — anyone at the expo can test it right on their phone!'</i>", st["td"]),
        ],
    ]
    story.append(style_table(Table(d_modules, colWidths=[115, 195, 202])))
    story.append(Spacer(1, 6))

    story.append(PageBreak())

    # 3. Step-by-Step Laptop Click Guide + Word-for-Word Demo Script
    story.append(Paragraph("3. Step-by-Step Laptop Click Checklist During Live Expo Demo", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#047857"), spaceAfter=5))
    click_steps = [
        [Paragraph("Step", st["th"]), Paragraph("What to Click on Screen", st["th"]), Paragraph("What Result to Point Out to Judges", st["th"])],
        [
            Paragraph("<b>Step 1</b>", st["td_bold"]),
            Paragraph("Open <b>Tab 0: ⚡ Live Working Model</b> -> Show the 3 scoreboard cards.", st["td"]),
            Paragraph("Point out: Task 1 started at <b>98.0%</b>. After Task 2, Standard AI crashed to <b>0.0%</b>, while MemoryMirror AI preserved Task 1 at <b>98.0%</b> AND got <b>100%</b> on Task 2!", st["td"]),
        ],
        [
            Paragraph("<b>Step 2</b>", st["td_bold"]),
            Paragraph("Under <b>Step 3 (Live Prediction)</b>, click <b>📌 Load TaskA_Normal_State</b>, then edit any sensor box (e.g., Sensor_Signal_1).", st["td"]),
            Paragraph("Show the two cards & confidence bar chart: Standard AI wrongly predicts <b>TaskB_Pressure_Surge</b>, while MemoryMirror AI correctly predicts <b>TaskA_Normal_State</b>!", st["td"]),
        ],
        [
            Paragraph("<b>Step 3</b>", st["td_bold"]),
            Paragraph("Edit any row in the top <b>Data Editor Table</b> (or upload CSV) -> Click <b>🚀 Train Both Models</b>, or try <b>⚡ Teach Both Models This Input Live!</b>", st["td"]),
            Paragraph("Prove real live working execution: numbers update dynamically from actual neural network gradient updates right in front of the judge!", st["td"]),
        ],
        [
            Paragraph("<b>Step 4</b>", st["td_bold"]),
            Paragraph("Quickly flash <b>Tab 3 (Benchmark)</b> & <b>Tab 4 (Synaptic Brain Network)</b>.", st["td"]),
            Paragraph("Show all 4 strategies head-to-head on the Radar chart and the 2D neural network topology with protected green/amber weights.", st["td"]),
        ],
    ]
    story.append(style_table(Table(click_steps, colWidths=[55, 215, 242])))
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Devashmitha's Exact Speaking Script (~1 min 45 sec)", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#047857"), spaceAfter=5))
    story.append(Paragraph(
        "<i>“Thank you Gauri! Respected judges, this is our live working model running both locally and on the cloud at "
        "<b>memory-mirror-ai.onrender.com</b>.<br/><br/>"
        "On <b>Tab 0</b>, you can see a real continual learning stream on an 8-channel Industrial Sensor Monitoring dataset. "
        "First, the neural network learned Task 1 (Normal Baseline & Thermal Alert) with <b>98% accuracy</b>. "
        "Then Task 2 arrived (Pressure Surge & Vibration Anomaly). Look at the scoreboard: <b>Standard AI completely forgot Task 1 — dropping from 98% down to 0%!</b> "
        "Meanwhile, <b>MemoryMirror AI</b> combines our Experience Replay memory buffer with EWC weight shielding to keep Task 1 at <b>98%</b> while learning Task 2 at <b>100%</b>.<br/><br/>"
        "Even better, let's test it with real input values right now! When I click <b>Load TaskA_Normal_State</b> — or adjust any sensor reading manually — "
        "you can see both neural networks run live inference: Standard AI hallucinates and wrongly outputs a Task B fault, while MemoryMirror AI accurately detects <b>TaskA_Normal_State</b> with high confidence.<br/><br/>"
        "You can even add new rows directly in the spreadsheet above, upload your own CSV file, or click <b>Teach Live</b> to train both models on a new sample right here! "
        "In <b>Tab 3 & Tab 4</b>, we also compare all 4 strategies side-by-side and visualize which hidden synapses stay locked. "
        "Now I hand back to Gauri to show the math, AI Advisor, and Compliance Certificate!”</i>",
        st["script"],
    ))

    # 5. Devashmitha's Judge Q&A
    story.append(Paragraph("5. Top Technical Questions for Devashmitha (Rapid Cheat Sheet)", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#047857"), spaceAfter=5))
    qas = [
        ("Q1: Did you build the neural network yourselves or just use a pre-trained API?",
         "<b>Answer:</b> 'We engineered our ContinualMLP engine ourselves using pure NumPy vectorized forward/backward passes, Adam optimization, Fisher Information calculation, and an Experience Replay reservoir in `memory_mirror/` — zero black-box API calls, verified by automated unit tests!'"),
        ("Q2: What happens if a hospital/company cannot store old raw samples for Replay due to privacy?",
         "<b>Answer:</b> 'Our dual architecture handles both! If storage/privacy allows a tiny 40-exemplar buffer, Replay + EWC gives maximum accuracy (~96–98%). If raw data is strictly forbidden (HIPAA/GDPR), switching to pure EWC protects weights mathematically with zero stored samples!'"),
        ("Q3: Can we really upload our own dataset?",
         "<b>Answer:</b> 'Yes! In Tab 0 Mode 1 you can edit or add rows directly in the live table, and in Mode 2 our `DatasetManager.create_from_csv()` automatically normalizes features, encodes classes, splits sequential tasks, and builds live input boxes for your columns!'"),
    ]
    for q, a in qas:
        story.append(Paragraph(f"<b>{q}</b>", st["h2_green"]))
        story.append(Paragraph(a, st["body"]))

    doc.build(story, canvasmaker=DevaNumberedCanvas)
    print(f"[SUCCESS] Devashmitha Expo PDF built: {filename}")


if __name__ == "__main__":
    g_name = "MemoryMirror_AI_Gauri_Dwivedi_Leader_Guide.pdf"
    d_name = "MemoryMirror_AI_Devashmitha_Reddy_Member_Guide.pdf"

    build_gauri_pdf(g_name)
    build_devashmitha_pdf(d_name)

    downloads_dir = r"C:\Users\devas\Downloads"
    if os.path.isdir(downloads_dir):
        shutil.copy2(g_name, os.path.join(downloads_dir, g_name))
        shutil.copy2(d_name, os.path.join(downloads_dir, d_name))
        print(f"[SUCCESS] Copied both PDFs to {downloads_dir}")
