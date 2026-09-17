"""Generates the two Project 2 documents as .docx files.

  - "ChE 55100 - Project 2 - Revised Description.docx" replaces the Project 2 section
    of the course's semester-project description document, and is sized to match the
    other four project descriptions.
  - "ChE 55100 - Project 2 - Team Guide.docx" carries the operational detail and goes
    only to the assigned team.

Kept so both can be regenerated if the starter kit changes.
    pip install python-docx && python _make_project2_docx.py
"""

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor


def new_doc():
    """A document styled to match the plain look of the course description file."""
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)

    for name, size in (("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11.5)):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        st.paragraph_format.space_before = Pt(12)
        st.paragraph_format.space_after = Pt(6)
    return doc


class Doc:
    def __init__(self):
        self.d = new_doc()

    def title(self, main, sub):
        for text, size in ((main, 14), (sub, 12.5)):
            par = self.d.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = par.add_run(text)
            run.bold = True
            run.font.size = Pt(size)

    def h(self, text, level=1):
        self.d.add_heading(text, level=level)

    def p(self, text, italic=False, indent=0):
        par = self.d.add_paragraph()
        if indent:
            par.paragraph_format.left_indent = Pt(indent)
        par.add_run(text).italic = italic
        return par

    def bullets(self, items, style="List Bullet"):
        for item in items:
            self.d.add_paragraph(item, style=style)

    def numbered(self, items):
        self.bullets(items, style="List Number")

    def table(self, headers, rows):
        t = self.d.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        for cell, text in zip(t.rows[0].cells, headers):
            cell.text = ""
            run = cell.paragraphs[0].add_run(text)
            run.bold = True
            run.font.size = Pt(10)
        for row in rows:
            for cell, text in zip(t.add_row().cells, row):
                cell.text = ""
                cell.paragraphs[0].add_run(text).font.size = Pt(10)
        self.d.add_paragraph()

    def save(self, path):
        self.d.save(path)
        print(f"wrote {path}")


TITLE_MAIN = "ChE 55100 Semester Research Project 2"
TITLE_SUB = ("Mobile and Distributed Pharmaceutical Manufacturing: Designing a More "
             "Resilient Drug Supply Network")

FINAL_QUESTION = (
    "For your selected pharmaceutical product, is mobile or distributed manufacturing "
    "justified? If so, where should capacity be located, how much capacity is required, "
    "and what is the economic or resilience advantage over conventional centralized "
    "manufacturing? If it is not justified, what would have to change — in cost, in "
    "regulation, in failure frequency, or in the technology itself — before it would be?")


# ==================================================================== description
def build_description():
    x = Doc()
    x.title(TITLE_MAIN, TITLE_SUB)

    x.p("Conventional pharmaceutical manufacturing relies heavily on large, "
        "geographically fixed facilities and global supply chains. Drug shortages, "
        "pandemics, geopolitical disruptions and rapidly changing regional demand have "
        "created increasing interest in distributed, modular and mobile pharmaceutical "
        "manufacturing. Distributed manufacturing places smaller production facilities "
        "closer to demand, while mobile manufacturing introduces an additional "
        "possibility: manufacturing modules that can themselves be relocated as demand or "
        "supply conditions change.")

    x.p("The objective of this project is to determine when centralized, distributed or "
        "mobile manufacturing provides the best pharmaceutical supply-chain strategy for "
        "a particular drug product.")

    x.p("Be warned that the obvious answer is probably wrong. On ordinary operating cost, "
        "in a world where nothing goes wrong, centralized manufacturing is normally "
        "cheapest: economies of scale in capital and production outweigh the savings from "
        "shorter delivery distances. That is not a defect of the analysis. It is why real "
        "pharmaceutical manufacturing is centralized, and it is precisely why the drug "
        "supply is as fragile as it is. A credible case for distributed or mobile "
        "manufacturing must therefore be built on what happens when something fails, and "
        "your task is to establish quantitatively whether that case holds for your "
        "product.")

    x.p("The project can build conceptually from the supplied mobile-distributed API "
        "manufacturing study, which treats API synthesis units as relocatable mini-plants "
        "within a five-echelon supply chain. A simplified teaching version of that model "
        "is provided as a working starter kit: two Jupyter notebooks, using only "
        "open-source software, that turn public CMS Medicare Part D prescription records "
        "into a geographic demand model and then design, cost and stress-test all three "
        "network strategies. The kit is a starting point rather than a constraint, and "
        "teams that extend or replace it will be credited for doing so. Operational "
        "detail is given in the accompanying Project 2 Team Guide.")

    x.h("Part I – Midterm: Technology Review, Supply-Chain Landscape and Case-Study "
        "Definition", 1)
    x.p("Investigate:")
    x.bullets([
        "What is meant by centralized, distributed, modular, mobile and point-of-care "
        "pharmaceutical manufacturing?",
        "What enabling technologies — continuous manufacturing, process intensification, "
        "modular equipment, automation, PAT and real-time release — make small-footprint "
        "manufacturing possible?",
        "What mobile or modular pharmaceutical platforms have been demonstrated, and at "
        "what scale?",
        "What types of products are particularly suitable or unsuitable?",
        "What regulatory challenges arise if equipment is relocated between manufacturing "
        "sites? In particular, how long does re-qualification of a relocated module "
        "realistically take? This is central to the final analysis and should be answered "
        "with a defended number rather than left qualitative.",
        "What are the advantages in terms of resilience, lead time, inventory and "
        "responsiveness?",
        "What economic advantages are lost by moving away from conventional economies of "
        "scale?",
        "How often do pharmaceutical manufacturing sites actually go offline, and for how "
        "long? An estimated annual failure rate will be needed in Part II.",
    ])

    x.p("Select a specific drug product for the case study and obtain publicly available "
        "information on demand, dosage, API requirements, historical shortages, "
        "geographic demand distribution and manufacturing locations. Establish before "
        "committing to the drug that a defensible demand basis exists for it; the "
        "provided pipeline screens for this, and a team drawn to a hospital-administered "
        "injectable will need a different data source than one studying a retail oral "
        "product. Deliver a working geographic demand model, reconciled against an "
        "independently published national figure, together with a sourced cost-parameter "
        "table, a justified candidate-site list, and the optimization formulation you "
        "intend to solve.")

    x.h("Part II – Final: Design, Stress-Test and Optimize a Pharmaceutical Manufacturing "
        "Network", 1)
    x.p("Construct a quantitative supply-chain model for the selected drug and compare, "
        "at minimum, centralized manufacturing (one or a small number of large "
        "conventional sites), fixed distributed manufacturing (several smaller facilities "
        "closer to demand) and mobile-distributed manufacturing (modular units that can "
        "be relocated between qualified sites). All three must face the same demand, the "
        "same candidate locations and the same objective, so that they differ only in "
        "their structural assumptions. Then:")
    x.numbered([
        "Solve each strategy against normal demand, decompose the cost, and explain what "
        "drives the ranking.",
        "Stress-test each network by removing one manufacturing site at a time. The "
        "design must be committed before the failure is revealed — a model told about an "
        "outage while it is still choosing where to build will design around it, which is "
        "clairvoyance rather than resilience. Sweep every site the network relies on and "
        "report the worst case as well as the average, keeping unmet demand separate from "
        "cost.",
        "Separate mobility from granularity. A mobile fleet is usually made of many small "
        "units, so part of any advantage is finer granularity rather than mobility; give "
        "the fixed network the same unit size and site count and re-run the test to "
        "isolate the two effects.",
        "Impose resilience as a design requirement — survive the loss of any one site — "
        "re-optimize, and report what that requirement costs each strategy to build.",
        "Convert the result into a break-even failure probability and compare it with the "
        "real plant-failure rate estimated in Part I.",
    ])
    x.p("Carry out at least three sensitivity analyses, identifying the crossover values "
        "at which the preferred strategy changes; candidates include outage duration, "
        "distribution cost, the regulatory cost of qualifying a site or relocating a "
        "module, economies of scale, correlated multi-site failures and demand dynamics. "
        "Verify the model against limit cases whose answers are known in advance, and "
        "discuss the limitations that would change your conclusion, in particular the "
        "absence of inventory and the assumption that a relocated module can produce "
        "immediately.")

    x.p("Teams will study different drugs, so results are not comparable between teams "
        "and will not be graded against one another. Credit belongs to the defensibility "
        "of the assumptions, the fairness of the comparison, the verification evidence "
        "and the quality of the recommendation. A team that concludes mobile "
        "manufacturing is not justified for its product, and establishes that "
        "convincingly, will score as well as a team that concludes the opposite.")

    x.p("The final report and presentation should provide a quantitative answer to:")
    x.p(FINAL_QUESTION, italic=True, indent=24)

    x.save("ChE 55100 - Project 2 - Revised Description.docx")


# ==================================================================== team guide
def build_guide():
    x = Doc()
    x.title("ChE 55100 – Project 2 Team Guide",
            "Mobile and Distributed Pharmaceutical Manufacturing: Designing a More "
            "Resilient Drug Supply Network")

    x.p("This guide accompanies the Project 2 description and is intended for the team "
        "assigned to the project. It describes the starter kit, the analyses expected in "
        "each half of the semester, the deliverables against which the work will be "
        "assessed, and the known limitations of the provided model.", italic=True)

    # ---------------------------------------------------------------- kit
    x.h("1. The starter kit", 1)
    x.p("A working starter kit is provided so that no team spends the semester building "
        "infrastructure instead of doing engineering. It consists of two Jupyter "
        "notebooks that run end to end, unmodified, in about 75 seconds on a standard "
        "laptop. Both use only open-source software: Python, Pyomo and the HiGHS solver. "
        "No commercial optimization licence is required.")

    x.table(
        ["Notebook", "What it does", "What you change"],
        [
            ["01_demand_from_data.ipynb",
             "Screens whether the CMS Medicare Part D data can support your chosen drug "
             "at all; extracts state-level prescription counts; reconciles the sum of the "
             "states against the published national total; converts prescriptions to "
             "kilograms of API per month using label dose; clusters states into demand "
             "regions and writes a small demand file.",
             "Drug name, year, dose and days-supplied conversion, the scale factor from "
             "Part D to national demand, and the number of demand regions."],
            ["02_network_design_core.ipynb",
             "Designs a centralized, a fixed-distributed and a mobile network for that "
             "demand and compares them; then removes one manufacturing site at a time and "
             "measures what each network can do about it; then re-optimizes under an "
             "explicit resilience requirement and prices the difference. Ends with a set "
             "of automatic verification checks.",
             "Candidate site locations, capacity and cost of each facility type, "
             "distribution cost, site qualification and module relocation cost, the "
             "penalty for unmet demand, and the timing and duration of the outage."],
        ])

    x.p("Every number you are expected to change is collected in a single clearly "
        "commented configuration cell near the top of each notebook. You do not need to "
        "edit optimization code to explore the problem, although you are welcome to. The "
        "mathematical formulation is written out in full before any code appears, and the "
        "code is written to match it symbol for symbol.")

    x.p("Also provided: a worked example built on real Medicare Part D data, so that you "
        "can see the expected form of the answer before running anything; the scripts "
        "that generate both notebooks; and a pinned requirements file.")

    x.p("The kit is a starting point, not a constraint. You may replace any part of it, "
        "model a different disruption, or build your own model entirely, provided the "
        "engineering reasoning is defended. Teams that extend the model will be credited "
        "for doing so.")

    x.p("Relationship to the supplied research study. The kit is a deliberately "
        "simplified relative of a published mobile-distributed API manufacturing model, "
        "which treats API synthesis units as relocatable mini-plants within a "
        "five-echelon supply chain of raw-material suppliers, API synthesis, drug-product "
        "manufacturing, warehouses and demand centers. The teaching version reduces this "
        "to a single production stage with three capacity options, removes the stochastic "
        "scenarios, and is deterministic, so that it solves in seconds and can be read in "
        "an afternoon. The research model remains available as a reference if you want to "
        "see the full formulation.")

    # ---------------------------------------------------------------- drug
    x.h("2. Choosing a drug and building the demand model", 1)
    x.p("Before committing to a drug, run it through the suitability screen in the first "
        "notebook. The CMS Medicare Part D prescriber file covers outpatient retail "
        "prescriptions for Medicare beneficiaries, who are predominantly aged 65 and "
        "over. Two consequences follow. First, it undercounts national demand and skews "
        "toward an older population, so it must be scaled, and justifying that scaling is "
        "itself a useful exercise. Second, hospital-administered injectables are almost "
        "invisible in it. A team attracted to an injectable oncology shortage such as "
        "cisplatin will need a completely different demand basis. Establishing this in "
        "the first half of the semester rather than the second is the reason drug "
        "selection is an assessed milestone.")

    x.p("You are not restricted to Part D. Any defensible demand basis is acceptable, "
        "including Medicare Part B, commercial claims data, incidence-based estimates "
        "built from disease prevalence and treatment guidelines, or population-scaled "
        "figures. What matters is that the basis is stated, its limitations are "
        "acknowledged, and the resulting demand is reconciled against at least one "
        "independent published figure.")

    x.p("Using the provided pipeline or one of your own, produce a geographic demand "
        "model for your drug: demand per region per month, in kilograms of API, with the "
        "conversion from prescriptions to API mass documented from the product label.")

    # ---------------------------------------------------------------- midterm
    x.h("3. Midterm deliverables", 1)
    x.p("A concise report and a 15-minute presentation containing:")
    x.numbered([
        "The technology, regulatory and economic review, with the re-qualification "
        "question addressed directly and quantitatively.",
        "A drug dossier: why this drug, what its shortage history is, what data exists, "
        "and an explicit verdict on whether the available data can support the analysis.",
        "A working demand model, presented as a map and a table, together with the "
        "reconciliation against the published national total.",
        "A cost-parameter table in which every entry is either cited or flagged as a "
        "stated assumption, covering capacity and capital cost for each facility type, "
        "production cost, distribution cost, site qualification cost, module relocation "
        "cost, and the penalty assigned to unmet demand.",
        "A candidate-site list with justification. The provided notebook places sites on "
        "a coarse geographic grid as a placeholder; you are expected to replace this with "
        "real locations argued from your technology review.",
        "The formulation you intend to solve, written in mathematics: sets, parameters, "
        "decision variables, objective and constraints.",
        "Evidence that the pipeline runs end to end on your own drug, even if only the "
        "baseline case has been solved.",
    ])

    # ---------------------------------------------------------------- analyses
    x.h("4. The required sequence of analyses", 1)
    x.p("The comparison must be made fair. All three strategies must face the same "
        "demand, the same candidate locations and the same objective, and must differ "
        "only in their structural assumptions and in the cost and capacity of the "
        "facility type each uses. Making comparisons fair is most of the work in a real "
        "study, and marks are available for doing it carefully.")

    x.p("Step 1 — Design. Solve each strategy against normal demand and compare them on "
        "cost. Decompose the total into capital, production, distribution, site "
        "qualification and any relocation cost, and explain which term drives the "
        "ranking. Expect centralized manufacturing to win here; if it does not, identify "
        "which of your cost assumptions is responsible and satisfy yourself that it is "
        "defensible.")

    x.p("Step 2 — Stress test. Take away one manufacturing site and measure what each "
        "network can do about it. Two points of method matter and will be assessed:")
    x.bullets([
        "The design must be frozen before the failure. If the model is told about the "
        "outage while it is still choosing where to build, it will quietly design around "
        "the problem and every strategy will appear resilient. That is not resilience, it "
        "is clairvoyance. Real networks are built before anyone knows what will fail, so "
        "the committed footprint must be fixed and only operational decisions allowed to "
        "respond.",
        "Do not test only one convenient failure. Remove each site the network relies on, "
        "one at a time, and report the worst case as well as the average. This is the N-1 "
        "contingency analysis used in power-system reliability, and the spread across "
        "contingencies is itself a measure of how exposed a network is to its own "
        "concentration.",
    ])
    x.p("Report cost and unmet demand separately. Unmet demand is what a health authority "
        "would care about, and converting it into dollars through a penalty term buries "
        "the very thing the project is about.")

    x.p("Step 3 — Separate mobility from granularity. A mobile fleet is usually made of "
        "many small units, while a fixed distributed network is made of fewer larger "
        "ones, so part of any resilience advantage is simply finer granularity rather "
        "than mobility. Isolate the two effects by giving the fixed network the same unit "
        "size and the same number of sites as the fleet and re-running the stress test. "
        "Whatever advantage survives is the value of mobility alone. Report both numbers. "
        "A report that conflates them has not answered the question the project asks.")

    x.p("Step 4 — Price resilience as a requirement. Rather than measuring resilience the "
        "networks happen to have, impose it: require each strategy to survive the loss of "
        "any one site, re-optimize, and report what that requirement costs to build. A "
        "centralized network cannot satisfy it with a single plant at all, which is "
        "itself a finding. Compare the premium each strategy pays and how much damage the "
        "requirement removes.")

    x.p("Step 5 — Break-even against reality. Combine the annual cost premium of the more "
        "resilient network with the loss it avoids to obtain a break-even failure "
        "probability: the annual chance of an outage above which the more expensive "
        "network is the cheaper choice in expectation. Compare that figure with the real "
        "plant-failure rate you estimated in Part I and state plainly whether the premium "
        "is justified. This is the central quantitative claim of the report.")

    # ---------------------------------------------------------------- sensitivity
    x.h("5. Sensitivity analyses", 1)
    x.p("At least three of the following should be carried out properly, with the numbers "
        "recorded and the mechanism explained. Presenting three thoroughly is worth more "
        "than listing all of them superficially.")
    x.bullets([
        "Outage duration. Sweep the length of the outage and plot worst-case damage "
        "against it for all three strategies. A short interruption can be absorbed by "
        "shipping further; a long one cannot. Locate the crossover and explain why the "
        "curves have different shapes, not merely different levels.",
        "Distribution cost. This is normally the least certain parameter and the one your "
        "conclusion is most sensitive to. Sweep it over at least two orders of magnitude, "
        "find the value at which centralized manufacturing stops winning, and compare "
        "that value with what distribution actually costs for your product.",
        "Regulatory cost. Raise site qualification and module relocation costs toward "
        "realistic GMP figures. At some point the fleet stops relocating even when a site "
        "goes dark, because moving costs more than the shortage it prevents. Find that "
        "threshold. It is the strongest quantitative argument against mobile "
        "manufacturing available to you, and finding it is worth more than advocacy.",
        "Economies of scale. Set the cost per unit of capacity equal across all three "
        "facility types. Distributed manufacturing should now win on distribution cost "
        "alone. Explain why this confirms the baseline result was driven by scale "
        "economies rather than by an artefact of the formulation.",
        "Correlated failures. Real disruptions are not always isolated: a hurricane, a "
        "regional power failure or a single contaminated raw-material supplier can remove "
        "several sites at once. Remove two nearby sites simultaneously and determine "
        "whether dispersed capacity does relatively better as failures multiply.",
        "Demand dynamics. Add seasonality, growth or a regional surge such as an "
        "epidemic. Mobility now has two possible justifications rather than one; design "
        "an experiment that separates the value of chasing demand from the value of "
        "surviving failure.",
    ])

    # ---------------------------------------------------------------- verification
    x.h("6. Verification", 1)
    x.p("A model that has not been tested is not evidence. The provided notebook ends "
        "with a set of automatic checks — conservation of material, capacity never "
        "exceeded, conservation of the module fleet, the outage genuinely enforced, a "
        "failure never making a network cheaper, and two limit cases in opposite "
        "directions — and these must still pass after your edits. Add at least one limit "
        "case of your own, chosen so that you know the correct answer in advance, and "
        "include a short verification memo with an audit of units.")

    # ---------------------------------------------------------------- final
    x.h("7. Final deliverables", 1)
    x.p("A final report and a 15-minute presentation containing:")
    x.numbered([
        "All three strategies solved on your drug and made cost-comparable, with the cost "
        "decomposition and an explanation of what drives the ranking.",
        "The N-1 contingency analysis, reporting worst case and average, with unmet "
        "demand stated separately from cost.",
        "Mobility separated from granularity, with both numbers stated.",
        "The cost of imposing a resilience requirement on each strategy, and the "
        "resulting break-even failure probability compared against a real, cited failure "
        "rate.",
        "At least three sensitivity analyses with the crossover values identified.",
        "Verification evidence.",
        "A one-page decision card: what should be built, where, at what scale, and under "
        "what conditions the recommendation would change.",
        "A limitations section and an honest regulatory reality check.",
    ])

    # ---------------------------------------------------------------- scope
    x.h("8. Scope expectations", 1)
    x.p("Teams differ in programming background, and no team should be able to fail to "
        "produce quantitative work. Three levels are defined, and the expected standard "
        "is the middle one.")
    x.table(
        ["Level", "What it involves"],
        [
            ["Minimum",
             "Your own drug through the provided pipeline, with the core notebook run "
             "otherwise unchanged. Report the cost comparison, the contingency sweep and "
             "the resilience premium for your drug. Because both notebooks already run "
             "end to end, this is reachable by any team, and it is already a quantitative "
             "engineering deliverable rather than a literature review."],
            ["Expected",
             "A justified candidate-site list replacing the placeholder grid, a "
             "cost-parameter table you sourced yourself, all five analysis steps carried "
             "out, at least three sensitivity analyses, and mobility separated from "
             "granularity. Full marks are calibrated to this level."],
            ["Beyond",
             "Extending the formulation itself: inventory as an alternative to "
             "flexibility, a re-qualification delay before a relocated module can "
             "produce, correlated multi-site failures, demand uncertainty through "
             "scenarios, a service-level constraint in place of a shortage penalty, or a "
             "second echelon. Each of these is a real weakness of the provided model that "
             "a strong team could identify and then fix."],
        ])

    # ---------------------------------------------------------------- limitations
    x.h("9. Limitations you are expected to confront", 1)
    x.p("The provided model is deliberately simplified. Naming its limitations, and "
        "explaining which of them would change your conclusion and in which direction, is "
        "worth more marks than pretending they do not exist. Two matter most:")
    x.bullets([
        "There is no inventory. Production must meet demand in the same period, so a "
        "fixed network has no way to build a buffer ahead of an outage. Real "
        "manufacturers hold safety stock precisely because it is cheaper than flexible "
        "capacity, so this omission flatters the mobile case.",
        "Recourse is instantaneous. A module relocates and produces within the same "
        "month, whereas real mobilization, installation, commissioning and "
        "re-qualification takes many months. Any measured advantage for mobility should "
        "therefore be treated as an upper bound.",
    ])
    x.p("Others include a single production stage rather than a full supply chain, "
        "deterministic and static demand, great-circle rather than road distances, "
        "regional centroids that place demand at the geometric centre of a state rather "
        "than in its cities, and cost as the only objective, which values neither "
        "equitable access nor patient outcomes.")

    # ---------------------------------------------------------------- assessment
    x.h("10. A note on assessment", 1)
    x.p("Teams will study different drugs, so objective values are not comparable between "
        "teams and will not be graded against one another. Credit belongs to the "
        "defensibility of the assumptions, the fairness of the comparison, the "
        "verification evidence and the quality of the recommendation.")
    x.p("A team that concludes mobile manufacturing is not justified for its product, and "
        "establishes that convincingly, will score as well as a team that concludes the "
        "opposite. Advocacy is not the deliverable; a defensible engineering judgement "
        "is.")

    x.p("The final report and presentation should provide a quantitative answer to:")
    x.p(FINAL_QUESTION, italic=True, indent=24)

    x.save("ChE 55100 - Project 2 - Team Guide.docx")


if __name__ == "__main__":
    build_description()
    build_guide()
