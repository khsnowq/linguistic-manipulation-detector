
const $ = id => document.getElementById(id);

let lastResult = null;

const examples = {
    manipulation: `Person1: If you really cared about me, you would help me.
Person2: I have my own problems.
Person1: After everything I have done for you, this is how you repay me?`,

    intimidation: `Person1: You need to do exactly what I tell you.
Person2: I don't think that's a good idea.
Person1: If you refuse, you will regret it.
Person2: Why are you threatening me?
Person1: Don't make me repeat myself.`,

    neutral: `Person1: Are you free tomorrow afternoon?
Person2: Yes, I finish work at three.
Person1: Would you like to have coffee?
Person2: Sure, let's meet at four.
Person1: Sounds good. See you tomorrow.`
};

function percent(value) {
    return (Number(value) * 100).toFixed(2) + "%";
}

// Escape text before inserting it into HTML.
function escapeHTML(value) {
    return String(value ?? "").replace(
        /[&<>"']/g,
        character => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        })[character]
    );
}

function updateCharCount() {
    $("charCount").textContent =
        $("dialogue").value.length + " characters";
}

function showError(message) {
    $("error").textContent = message;
    $("error").hidden = false;
}

function setLoading(active) {
    $("loading").hidden = !active;
    $("analyzeBtn").disabled = active;
    $("clearBtn").disabled = active;
    $("dialogue").disabled = active;

    document.querySelectorAll("[data-example]")
        .forEach(button => {
            button.disabled = active;
        });

    $("analyzeBtn").textContent = active
        ? "Analyzing..."
        : "Analyze dialogue";
}

// 1. Binary classification
function renderBinary(binary) {

    const positive = binary.prediction === 1;

    $("binaryLabel").textContent = positive
        ? "Potential manipulation detected"
        : "No manipulation detected by binary model";

    $("binaryStatus").textContent = positive
        ? "Above threshold"
        : "Below threshold";

    $("binaryStatus").className = positive
        ? "tag positive"
        : "tag negative";

    $("binaryScore").textContent =
        percent(binary.probability);

    $("binaryScore").style.color = positive
        ? "#b45309"
        : "#15803d";

    $("binaryBar").style.width =
        percent(binary.probability);

    $("binaryBar").className = positive
        ? "progress-fill flagged"
        : "progress-fill";

    $("foldScores").innerHTML =
        binary.fold_probabilities.map(
            (probability, index) => `
                <div class="technique-row">
                    <div class="technique-heading">
                        <span>Fold ${index + 1}</span>
                        <strong>${percent(probability)}</strong>
                    </div>
                </div>
            `
        ).join("");
}

// 2. Multi-label technique classification
function renderTechniques(techniques) {

    $("techniques").innerHTML = techniques.map(item => {

        const label = item.detected
            ? '<span class="detected-label">Potential</span>'
            : "";

        const barClass = item.detected
            ? "progress-fill flagged"
            : "progress-fill";

        return `
            <div class="technique-row">

                <div class="technique-heading">
                    <div>
                        <span class="technique-name">
                            ${escapeHTML(item.name)}
                        </span>
                        ${label}
                    </div>

                    <strong>
                        ${percent(item.probability)}
                    </strong>
                </div>

                <div class="progress">
                    <div class="${barClass}"
                         style="width:${percent(item.probability)}">
                    </div>
                    <div class="threshold"></div>
                </div>

            </div>
        `;

    }).join("");
}

// 3. Turn-level evidence
function turnHTML(turn, rank = null) {

    const className = turn.detected
        ? "turn flagged"
        : "turn";

    const rankLabel = rank !== null
        ? `<span class="rank">#${rank}</span>`
        : "";

    const status = turn.detected
        ? "Flagged as potential evidence"
        : "Below evidence threshold";

    const speaker = turn.original_speaker
        || turn.speaker;

    return `
        <article class="${className}">

            <div class="turn-header">
                <strong>
                    ${rankLabel}
                    ${escapeHTML(speaker)}
                    · Turn ${Number(turn.turn_id) + 1}
                </strong>

                <span class="score">
                    ${percent(turn.probability)}
                </span>
            </div>

            <div class="turn-text">${escapeHTML(turn.text)}</div>

            <div class="turn-status">
                ${status}
            </div>

        </article>
    `;
}

function renderEvidence(evidence) {

    $("evidence").innerHTML = evidence
        .map(turn => turnHTML(turn))
        .join("");
}

// 4. Ranked evidence
function renderTopEvidence(evidence) {

    $("topEvidence").innerHTML = evidence
        .map((turn, index) =>
            turnHTML(turn, index + 1)
        )
        .join("");
}

// 5. Warnings
function renderWarnings(data) {

    const warnings = [...(data.warnings || [])];

    $("warningsPanel").hidden =
        warnings.length === 0;

    $("warnings").innerHTML = warnings
        .map(message => `
            <div class="warning-item">
                ${escapeHTML(message)}
            </div>
        `)
        .join("");
}

// 6. Complete result
function renderResults(data) {

    $("turnCount").textContent =
        data.summary.n_turns;

    $("techniqueCount").textContent =
        data.summary.n_detected_techniques;

    $("evidenceCount").textContent =
        data.summary.n_detected_evidence;

    $("runtime").textContent =
        (data.inference_ms / 1000).toFixed(2) + " s";

    renderBinary(data.binary);
    renderTechniques(data.techniques);
    renderEvidence(data.evidence);
    renderTopEvidence(data.top_evidence);
    renderWarnings(data);

    $("results").hidden = false;

    $("results").scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}

// 7. API request
async function analyzeDialogue() {

    const dialogue = $("dialogue").value.trim();

    $("error").hidden = true;

    if (!dialogue) {
        showError("Please enter a dialogue.");
        return;
    }

    if (dialogue.length > 30000) {
        showError("Dialogue exceeds the character limit.");
        return;
    }

    lastResult = null;
    $("results").hidden = true;

    setLoading(true);

    try {

        const response = await fetch("/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ dialogue })
        });

        const data = await response.json();

        if (!response.ok) {

            const message =
                typeof data.detail === "string"
                    ? data.detail
                    : JSON.stringify(data.detail);

            throw new Error(
                message || "Analysis failed."
            );
        }

        renderResults(data);
        lastResult = data;

    } catch (error) {

        showError(
            error.message ||
            "Unable to connect to the analysis service."
        );

    } finally {

        setLoading(false);
    }
}

// 8. Export analysis results
function downloadResult() {

    if (!lastResult) {
        return;
    }

    const blob = new Blob(
        [JSON.stringify(lastResult, null, 2)],
        { type: "application/json" }
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = "manipulation_analysis.json";

    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);
}

// 9. Event listeners
$("dialogue").addEventListener(
    "input",
    updateCharCount
);

$("analyzeBtn").addEventListener(
    "click",
    analyzeDialogue
);

$("downloadBtn").addEventListener(
    "click",
    downloadResult
);

$("clearBtn").addEventListener("click", () => {

    $("dialogue").value = "";
    $("results").hidden = true;
    $("error").hidden = true;

    lastResult = null;

    updateCharCount();
});

document.querySelectorAll("[data-example]")
    .forEach(button => {

        button.addEventListener("click", () => {

            $("dialogue").value =
                examples[button.dataset.example];

            $("results").hidden = true;
            $("error").hidden = true;

            lastResult = null;

            updateCharCount();
        });
    });

updateCharCount();
