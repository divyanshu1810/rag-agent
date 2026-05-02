"""
data/sample_data.py — Generates the internal knowledge base corpus and
mock external PDF documents used to populate ChromaDB on first run.
"""
from __future__ import annotations

# ── Internal Knowledge Base (FAQs + Documentation) ────────────────────────────

KB_DOCUMENTS: list[dict] = [
    # ── HR / Onboarding ───────────────────────────────────────────────────────
    {
        "id": "kb-001",
        "source": "hr_faq",
        "title": "Employee Onboarding FAQ",
        "content": (
            "Q: How do I request access to internal systems on my first day?\n"
            "A: Submit an IT Access Request via the ServiceDesk portal (help.internal). "
            "Your manager must approve within 24 hours. Access is provisioned within 2 business days. "
            "Include your employee ID, role, and the specific systems required.\n\n"
            "Q: What is the probation period for new employees?\n"
            "A: All new hires undergo a 90-day probation period. During this time, "
            "you will have bi-weekly check-ins with your manager and HR. "
            "A formal performance review is conducted at day 60 and day 90.\n\n"
            "Q: How do I enroll in the company health insurance plan?\n"
            "A: Visit the Employee Benefits Portal within 30 days of your start date. "
            "Choose from three tiers: Basic, Standard, and Premium. "
            "Dependents can be added during the enrollment window or after qualifying life events."
        ),
        "tags": ["onboarding", "hr", "access", "benefits", "probation"],
    },
    {
        "id": "kb-002",
        "source": "hr_policy",
        "title": "Leave and Absence Policy",
        "content": (
            "Annual Leave: Full-time employees accrue 20 days of annual leave per calendar year. "
            "Unused leave can be carried over up to 5 days. Leave requests must be submitted "
            "at least 2 weeks in advance via the HR portal.\n\n"
            "Sick Leave: Employees receive 10 paid sick days per year. "
            "For absences exceeding 3 consecutive days, a medical certificate is required. "
            "Sick leave does not carry over to the next year.\n\n"
            "Parental Leave: Primary caregivers receive 16 weeks of fully paid parental leave. "
            "Secondary caregivers receive 4 weeks. Additional unpaid leave may be requested "
            "and is subject to manager approval.\n\n"
            "Bereavement Leave: 5 days paid leave for the loss of an immediate family member, "
            "3 days for extended family."
        ),
        "tags": ["leave", "absence", "sick", "parental", "bereavement", "hr"],
    },
    # ── IT / Security ──────────────────────────────────────────────────────────
    {
        "id": "kb-003",
        "source": "it_security",
        "title": "Information Security Policy",
        "content": (
            "Password Policy: All passwords must be at least 12 characters, include uppercase, "
            "lowercase, numbers, and symbols. Passwords expire every 90 days. "
            "Reuse of the last 10 passwords is prohibited. MFA is mandatory for all systems.\n\n"
            "Data Classification: Data is classified as Public, Internal, Confidential, or "
            "Restricted. Restricted data (PII, financial records) must be encrypted at rest "
            "and in transit using AES-256. Sharing Restricted data externally requires CISO approval.\n\n"
            "Incident Response: Report security incidents immediately to security@internal or "
            "call the 24/7 Security Hotline. Do not attempt to remediate on your own. "
            "All incidents are logged and escalated within 15 minutes.\n\n"
            "Acceptable Use: Company devices may not be used for personal business activities, "
            "cryptocurrency mining, or accessing prohibited content. VPN is required when "
            "accessing internal systems remotely."
        ),
        "tags": ["security", "password", "data", "incident", "policy", "it"],
    },
    {
        "id": "kb-004",
        "source": "it_faq",
        "title": "IT Support FAQ",
        "content": (
            "Q: How do I reset my password?\n"
            "A: Visit account.internal/reset or call the IT Helpdesk at ext. 4357. "
            "Self-service reset requires your registered mobile number for MFA.\n\n"
            "Q: How do I set up VPN on my personal device?\n"
            "A: Download the GlobalProtect client from it.internal/downloads. "
            "Use your corporate email and password. Connect to gateway: vpn.company.com. "
            "Contact IT if you experience connection issues.\n\n"
            "Q: My laptop is running slowly — what should I do?\n"
            "A: First, restart the device. Clear browser cache and disable unused startup programs. "
            "If the issue persists, submit a ticket via ServiceDesk with your device serial number "
            "and a description of symptoms. Hardware upgrades require manager approval."
        ),
        "tags": ["it", "password", "vpn", "laptop", "support", "helpdesk"],
    },
    # ── Finance / Expenses ─────────────────────────────────────────────────────
    {
        "id": "kb-005",
        "source": "finance_policy",
        "title": "Expense and Reimbursement Policy",
        "content": (
            "Expense Submission: All business expenses must be submitted within 30 days of "
            "incurrence via the Concur Expense system. Receipts are required for any expense "
            "over $25. Missing receipts require a signed affidavit.\n\n"
            "Approval Limits: Expenses under $500 require manager approval. "
            "Expenses between $500–$2,000 require VP approval. "
            "Expenses exceeding $2,000 require CFO sign-off.\n\n"
            "Travel: Book flights and hotels through the approved TravelConnect portal. "
            "Economy class is standard for flights under 6 hours. Business class requires "
            "VP pre-approval. Hotel rates should not exceed $250/night in Tier 1 cities.\n\n"
            "Meals: Per diem rates: Breakfast $15, Lunch $25, Dinner $50. "
            "Client entertainment meals have a separate limit of $150 per person with CRM entry required."
        ),
        "tags": ["expense", "reimbursement", "finance", "travel", "approval"],
    },
    # ── Product / Engineering ──────────────────────────────────────────────────
    {
        "id": "kb-006",
        "source": "engineering_docs",
        "title": "Software Development Lifecycle (SDLC) Guide",
        "content": (
            "Sprint Planning: Two-week sprints. Backlog grooming occurs every Thursday. "
            "Story points follow a Fibonacci scale (1, 2, 3, 5, 8, 13). "
            "Velocity is tracked per team over a rolling 6-sprint window.\n\n"
            "Code Review: All PRs require at least 2 approvals before merging to main. "
            "Security-sensitive changes require an additional review from the Security team. "
            "PRs older than 5 days without activity are auto-flagged in Slack.\n\n"
            "Release Management: Releases follow semantic versioning (MAJOR.MINOR.PATCH). "
            "Production deploys occur every Tuesday and Thursday at 2 PM UTC. "
            "Hotfixes can be deployed at any time with on-call engineer approval. "
            "All releases require a rollback plan documented in the deployment ticket.\n\n"
            "Testing Standards: Minimum 80% unit test coverage required. "
            "Integration tests run in CI/CD pipeline. Load testing mandatory for APIs "
            "handling >1000 req/min."
        ),
        "tags": ["engineering", "sdlc", "sprint", "code review", "release", "testing"],
    },
    {
        "id": "kb-007",
        "source": "engineering_docs",
        "title": "API Design Standards",
        "content": (
            "RESTful conventions must be followed. Use nouns for resource endpoints, "
            "HTTP verbs for operations (GET, POST, PUT, PATCH, DELETE). "
            "All responses return JSON. Use 200, 201, 400, 401, 403, 404, 409, 500 appropriately.\n\n"
            "Versioning: APIs are versioned via URL path (/v1/, /v2/). "
            "Deprecated versions remain supported for 12 months after new version GA.\n\n"
            "Authentication: All APIs require Bearer token (JWT). "
            "Tokens expire after 1 hour. Refresh tokens valid for 30 days. "
            "OAuth2 scopes must be documented in the API spec.\n\n"
            "Rate Limiting: Default rate limit is 1000 requests/minute per client. "
            "Headers X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset must be included. "
            "429 Too Many Requests response with Retry-After header on breach."
        ),
        "tags": ["api", "rest", "versioning", "authentication", "rate limiting", "engineering"],
    },
    # ── Compliance / Legal ─────────────────────────────────────────────────────
    {
        "id": "kb-008",
        "source": "compliance",
        "title": "GDPR Compliance Guidelines",
        "content": (
            "Data Subject Rights: Employees must be able to respond to Subject Access Requests (SARs) "
            "within 30 days. Right to erasure ('right to be forgotten') must be fulfilled within "
            "30 days unless legitimate grounds exist to retain data.\n\n"
            "Consent: Explicit consent must be obtained before collecting personal data. "
            "Consent records must be maintained. Withdrawal of consent must be as easy as granting it.\n\n"
            "Data Breach: A data breach affecting EU citizens must be reported to the supervisory "
            "authority within 72 hours. Affected individuals must be notified without undue delay "
            "if the breach poses high risk.\n\n"
            "Data Processing Agreements: Third-party processors must sign a DPA before any "
            "personal data is shared. All DPAs are maintained by the Legal team in the contract repository."
        ),
        "tags": ["gdpr", "compliance", "data", "privacy", "legal", "breach"],
    },
]

# ── External Storage: Mock PDF Documents ──────────────────────────────────────

PDF_DOCUMENTS: list[dict] = [
    {
        "id": "pdf-001",
        "source": "external_pdf",
        "filename": "Q4_2024_Financial_Report.pdf",
        "title": "Q4 2024 Annual Financial Report",
        "content": (
            "Executive Summary: The company achieved record revenue of $142.7M in Q4 2024, "
            "representing a 23% year-over-year growth. EBITDA margin improved to 28.4% from 24.1% "
            "in Q4 2023. Net income of $31.2M exceeded analyst consensus of $28.5M.\n\n"
            "Revenue Breakdown: SaaS subscriptions contributed 68% of revenue ($97M). "
            "Professional services contributed 22% ($31.4M). Hardware and other 10% ($14.3M). "
            "Annual Recurring Revenue (ARR) reached $387M, up 31% YoY.\n\n"
            "Operating Metrics: Customer count grew to 4,850 enterprise customers (+18% YoY). "
            "Net Revenue Retention (NRR) stands at 118%. Customer Acquisition Cost (CAC) reduced "
            "by 12% through improved marketing efficiency. Churn rate maintained below 3% annually.\n\n"
            "Outlook FY2025: Management guides for $580–600M in revenue. "
            "Continued investment in AI/ML product features and geographic expansion to APAC. "
            "Headcount expected to grow from 1,200 to 1,600 employees."
        ),
        "tags": ["finance", "revenue", "quarterly report", "saas", "metrics"],
    },
    {
        "id": "pdf-002",
        "source": "external_pdf",
        "filename": "Product_Roadmap_2025.pdf",
        "title": "Product Roadmap 2025 — Strategic Initiatives",
        "content": (
            "H1 2025 Initiatives:\n"
            "1. AI Assistant Integration: Embed LLM-powered assistant across all product modules. "
            "Target: 50% reduction in support tickets. Launch: March 2025.\n"
            "2. Mobile Application v3.0: Complete redesign with offline-first architecture. "
            "iOS and Android launch simultaneously. Target DAU: 25,000 by June.\n"
            "3. Enterprise SSO Expansion: Support for SAML 2.0, OIDC, and Azure AD. "
            "Required for 15 enterprise deals in pipeline.\n\n"
            "H2 2025 Initiatives:\n"
            "4. Analytics Dashboard Pro: Real-time dashboards with predictive analytics. "
            "Powered by ClickHouse for sub-second query performance.\n"
            "5. Global CDN Rollout: Deploy to 12 new PoPs in APAC and EMEA. "
            "Target: <100ms latency for 95th percentile globally.\n"
            "6. Compliance Module: SOC2 Type II and ISO 27001 evidence collection automation. "
            "Reduces audit preparation time by 70%.\n\n"
            "Engineering Capacity: 8 product squads, 3 platform squads, 2 data squads. "
            "Each initiative has a dedicated DRI (Directly Responsible Individual)."
        ),
        "tags": ["product", "roadmap", "2025", "ai", "mobile", "enterprise", "analytics"],
    },
    {
        "id": "pdf-003",
        "source": "external_pdf",
        "filename": "Customer_Success_Playbook.pdf",
        "title": "Customer Success Playbook v2.1",
        "content": (
            "Onboarding Framework (Days 1–30): Dedicated CSM assigned within 24 hours of contract sign. "
            "Kickoff call within 3 business days. Technical setup and data migration in week 1–2. "
            "Admin training in week 2–3. Go-live by day 21. Hypercare support for 30 days post go-live.\n\n"
            "Health Score Methodology: Accounts scored 0–100 across 4 dimensions: "
            "Product Usage (40%), Support Ticket Volume (20%), NPS Score (25%), Contract Renewal Risk (15%). "
            "Scores below 60 trigger a red account alert and escalation to VP Customer Success.\n\n"
            "Escalation Paths: L1 — CSM handles issues independently. "
            "L2 — CSM + Technical Support involvement. "
            "L3 — VP CS + Engineering. L4 — Executive Sponsor engagement.\n\n"
            "Renewal Process: Renewal discussions begin 120 days before contract end date. "
            "Multi-year discount: 2-year = 8%, 3-year = 15%. "
            "Expansion playbook triggered when usage exceeds 80% of licensed capacity. "
            "QBRs (Quarterly Business Reviews) mandatory for accounts >$100K ARR."
        ),
        "tags": ["customer success", "onboarding", "renewal", "health score", "csm"],
    },
    {
        "id": "pdf-004",
        "source": "external_pdf",
        "filename": "ML_Infrastructure_Architecture.pdf",
        "title": "Machine Learning Infrastructure Architecture Guide",
        "content": (
            "Overview: The ML platform is built on Kubernetes (EKS) with GPU node pools for training. "
            "Feature store powered by Feast with Redis online store and S3 offline store. "
            "Model registry uses MLflow with PostgreSQL backend.\n\n"
            "Training Pipeline: Data ingestion from S3 via Apache Spark. "
            "Feature engineering with dbt transformations. "
            "Hyperparameter tuning via Optuna. Distributed training using PyTorch DDP on p3.8xlarge instances. "
            "Average training job cost: $45–120 depending on model size.\n\n"
            "Serving Infrastructure: Models served via Triton Inference Server. "
            "A/B testing framework with traffic splitting at nginx layer. "
            "Model latency SLA: p50 <50ms, p99 <200ms. "
            "Auto-scaling based on queue depth with Karpenter node provisioner.\n\n"
            "Monitoring: Evidently AI for data drift detection. "
            "Grafana dashboards for latency, throughput, and error rates. "
            "Alerts on PSI > 0.2 (feature drift) or accuracy drop >5% vs baseline. "
            "Retraining triggered automatically when drift thresholds are breached."
        ),
        "tags": ["ml", "infrastructure", "kubernetes", "training", "serving", "monitoring"],
    },
]

# ── Glossary (used by Tool Enrichment Agent) ───────────────────────────────────

GLOSSARY: dict[str, str] = {
    "ARR": "Annual Recurring Revenue — the normalized annualized revenue from all active subscriptions.",
    "NRR": "Net Revenue Retention — measures revenue retained from existing customers including expansion, contraction, and churn.",
    "CAC": "Customer Acquisition Cost — total sales and marketing spend divided by number of new customers acquired.",
    "EBITDA": "Earnings Before Interest, Taxes, Depreciation, and Amortization — a measure of core operating profitability.",
    "DPA": "Data Processing Agreement — a legally binding contract between a data controller and processor under GDPR.",
    "SAR": "Subject Access Request — a request from an individual to see the personal data held about them.",
    "SLA": "Service Level Agreement — a commitment between a service provider and a client defining service standards.",
    "CSM": "Customer Success Manager — dedicated account manager responsible for onboarding and retention.",
    "DRI": "Directly Responsible Individual — the single owner of an initiative or decision.",
    "CI/CD": "Continuous Integration / Continuous Deployment — automated pipeline for building, testing, and releasing software.",
    "MFA": "Multi-Factor Authentication — security mechanism requiring two or more verification methods.",
    "PII": "Personally Identifiable Information — data that can identify a specific individual.",
    "QBR": "Quarterly Business Review — strategic review meeting with a customer to assess value and roadmap alignment.",
    "PoP": "Point of Presence — a geographic location where CDN infrastructure is deployed.",
    "PSI": "Population Stability Index — a measure used in ML to detect feature distribution drift.",
    "VPN": "Virtual Private Network — encrypted connection allowing secure remote access to internal networks.",
    "SDLC": "Software Development Lifecycle — the structured process for planning, creating, testing, and deploying software.",
    "JWT": "JSON Web Token — a compact, URL-safe means of representing claims to be transferred between two parties.",
    "PR": "Pull Request — a proposed code change submitted for review before merging into the main branch.",
    "DAU": "Daily Active Users — the number of unique users who engage with a product on a given day.",
}
