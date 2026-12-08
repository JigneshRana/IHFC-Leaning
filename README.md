# IHFC AIML Learning

Course notes, projects and capstones from the IHFC AI/ML programme.

## Capstone projects: live apps

| Capstone | What it does | Live app |
|---|---|---|
| [1. Autonomous Driving](Capstone/Capstone1_Autonomous_Driving/README.md) | YOLOv8s vehicle detection (11 classes) + Tesla fatal-crash / Autopilot analysis | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone1-autodriving.streamlit.app) |
| [2. Preserving Heritage](Capstone/Capstone2_Heritage_Tourism/README.md) | ResNet50 classifier for 10 historical structure types + tourism EDA and recommender | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone2-heritage.streamlit.app) |
| [3. Sales Forecasting](Capstone/Capstone3_Sales_Forecasting/README.md) | Restaurant sales EDA + Random Forest / XGBoost / Linear Regression forecast for 2022 | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone3-sales-forecasting.streamlit.app) |

More detail: [Capstone/README.md](Capstone/README.md).

## Get the code

**Repository:** https://github.com/JigneshRana/IHFC-Leaning

```bash
# 1. Clone the repository (default branch: Master)
git clone https://github.com/JigneshRana/IHFC-Leaning.git
cd IHFC-Leaning

# 2. Create and activate a virtual environment (Python 3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Run one of the capstone apps locally, e.g. Capstone 3
pip install -r Capstone/Capstone3_Sales_Forecasting/app/requirements.txt
streamlit run Capstone/Capstone3_Sales_Forecasting/app/streamlit_app.py
```

The app opens at http://localhost:8501. Swap the folder for `Capstone1_Autonomous_Driving` or `Capstone2_Heritage_Tourism` to run the other apps; each app has its own `requirements.txt` and ships the small model/data files it needs.

To open the notebooks instead: `pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl`, then `jupyter lab`.

**Notes**
- Many folder names contain spaces, so put paths in quotes, e.g. `cd "6. Advance Generative AI"`.
- The course datasets are **not** in the repository (size and licence). The notebooks expect them in `Capstone/Datasets/` (see each capstone's README). The Streamlit apps do not need them.
- To get the latest changes later: `git pull origin Master`.

## Documentation index

Every guide and note in this repository, grouped by topic. Start with the course notes for theory, then the project plans/explanations to see the theory applied, and the capstones for end-to-end work.

### Course notes (theory)
| Document | What it covers |
|---|---|
| [Machine Learning: README](4.IHFC%20AIML%3A%20Machine%20Learning/README.md) | Overview of the Machine Learning module folder |
| [Machine Learning class notes](4.IHFC%20AIML%3A%20Machine%20Learning/ClassnoteMachineLearning.md) | Complete, structured ML class notes and concepts |
| [Machine Learning master guide](4.IHFC%20AIML%3A%20Machine%20Learning/Machine_Learning_Complete_Master_Guide.md) | Exhaustive ML reference with project mapping |
| [Data-to-model steps](4.IHFC%20AIML%3A%20Machine%20Learning/data-to-model-steps.md) | Step-by-step ML pipeline: raw data → trained, evaluated model |
| [Deep Learning class notes](5.%20Deep%20Learning%20Specialization/ClassnoteDeepLearning.md) | Deep learning theory, mathematics and practical implementation |
| [Deep Learning notes (Gujarati)](5.%20Deep%20Learning%20Specialization/ClassnoteDeepLearning_Gujarati.md) | The deep learning notes in Gujarati |
| [Advanced Generative AI class notes](6.%20Advance%20Generative%20AI/ClassnoteAdvanceGenerativeAI.md) | Generative AI and agentic systems, with references and papers |

### Glossaries (concepts with real-world use cases)
| Document | What it covers |
|---|---|
| [Core concept glossary](definitions.md) | Key data science and ML concepts explained intuitively and technically |
| [Indian stock market](definitions_indian_stock_market.md) | Data science / ML terms applied to the Indian stock market |
| [Product & marketing analytics](definitions_product_marketing.md) | Terms applied to product management and marketing |
| [SaaS product company](definitions_saas.md) | Terms applied to a Software-as-a-Service business |
| [SDLC & DevOps analytics](definitions_sdlc_devops.md) | Terms applied to software delivery and DevOps |
| [Security analytics](definitions_security.md) | Terms applied to security analytics and cybersecurity |

### Course projects
Each project has a **plan** (problem, requirements, steps) and an **explanation** (why each method was chosen).

| Document | What it covers |
|---|---|
| [Project 1: Customer orders (README)](Python-project1/README.md) | Analysing e-commerce orders with Python data structures |
| [Project 1: detailed README](Python-project1/doc/README.md) | Full project description and how to run it |
| [Project 1: product plan](Python-project1/doc/PRODUCT_PLAN.md) | Business goals and expected insights |
| [Project 1: technical plan](Python-project1/doc/TECHNICAL_PLAN.md) | Design and implementation plan |
| [Project 3: Sales analysis, plan](project3%20-%20SalesAnalysis/problem_description/project_plan.md) | AAL Q4 2020 sales analysis roadmap |
| [Project 3: Sales analysis, explanation](project3%20-%20SalesAnalysis/problem_description/project_explanation.md) | Why each analysis method was used |
| [Project 3 (submission): plan](project3%20-%20SalesAnalysis%20-%20submission/problem_description/project_plan.md) | Plan for the submitted version |
| [Project 3 (submission): explanation](project3%20-%20SalesAnalysis%20-%20submission/problem_description/project_explanation.md) | Explanation for the submitted version |
| [Project 4: Marketing campaigns, plan](project4%20-%20MarketingCampaigns/problem_description/project_plan.md) | Problem, data dictionary and roadmap |
| [Project 4: Marketing campaigns, explanation](project4%20-%20MarketingCampaigns/problem_description/project_explanation.md) | Why each method was used |
| [Project 4.1: Employee turnover, plan](Project%204.1%20Employee%20Turnover%20Analytics/project_plan.md) | Problem, requirements and task list |
| [Project 4.1: Employee turnover, explanation](Project%204.1%20Employee%20Turnover%20Analytics/project_explanation.md) | Methods, maths and library choices explained |
| [Project 4.2: Song cohorts, plan](Project%204.2%20Creating%20Cohorts%20of%20Song/project_plan.md) | Problem, requirements and task list |
| [Project 4.2: Song cohorts, explanation](Project%204.2%20Creating%20Cohorts%20of%20Song/project_explanation.md) | Clustering methods and choices explained |
| [Project 5.1: Home loan, plan](Project5.1%20Home%20Loan%20Data%20Analysis/plan.md) | Deep learning plan for loan-default prediction |
| [Project 5.1: Home loan, explanation](Project5.1%20Home%20Loan%20Data%20Analysis/explanation.md) | The "why" behind every modelling choice |
| [Project 5.1: v1 vs v2 observations](Project5.1%20Home%20Loan%20Data%20Analysis/observations_v1_v2.md) | Results and workarounds across the two versions |
| [Project 5.2: Lending Club, plan](Project5.2%20Lending%20Club%20Loan%20Data%20Analysis/plan.md) | Deep learning plan for loan repayment prediction |
| [Project 5.2: Lending Club, explanation](Project5.2%20Lending%20Club%20Loan%20Data%20Analysis/explanation.md) | The "why" behind every modelling choice |

### Capstones
| Document | What it covers |
|---|---|
| [Capstones overview](Capstone/README.md) | The three capstones, live apps and how the data is handled |
| [Capstone 1: results](Capstone/Capstone1_Autonomous_Driving/README.md) | YOLO vehicle detection + Tesla Autopilot analysis: results and how to run |
| [Capstone 1: step-by-step guide](Capstone/Capstone1_Autonomous_Driving/CAPSTONE1_GUIDE.md) | Flowcharts, steps and data gotchas |
| [Capstone 2: results](Capstone/Capstone2_Heritage_Tourism/README.md) | Structure classifier + tourism recommender: results and how to run |
| [Capstone 2: step-by-step guide](Capstone/Capstone2_Heritage_Tourism/CAPSTONE2_GUIDE.md) | Flowcharts, steps and data gotchas |
| [Capstone 2: plan](Capstone/Capstone2_Heritage_Tourism/plan.md) | Original project plan |
| [Capstone 3: results](Capstone/Capstone3_Sales_Forecasting/README.md) | Sales EDA + forecasting: results and how to run |
| [Capstone 3: step-by-step guide](Capstone/Capstone3_Sales_Forecasting/CAPSTONE3_GUIDE.md) | Flowcharts, steps, dashboard wireframe |

### Learning tracker (workspace memory)
| Document | What it covers |
|---|---|
| [Workspace memory overview](.memory/README.md) | What the tracker files are and how they are used |
| [Curriculum](.memory/curriculum.md) | All lessons, notebooks and datasets in the course |
| [Projects & capstones](.memory/projects.md) | Status of every assignment, project and capstone |
| [Learning progress](.memory/learning_progress.md) | Current topic, past questions and what comes next |

### Folders with notebooks only
These hold lesson notebooks and code without a separate guide: [3. Applied Data Science with Python](3.%20IHFC%20AIML%3A%20Applied%20Data%20Science%20with%20Python), [Python-project2](Python-project2), [Project5 - Incremental Capstone](Project5%20-%20Incremental_Capstone%20%28lession%203%29).
