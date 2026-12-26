// =====================================
// GET HTML ELEMENTS
// =====================================

const emailForm = document.getElementById("emailForm");
const emailInput = document.getElementById("emailInput");

const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");

const loading = document.getElementById("loading");
const errorBox = document.getElementById("errorBox");

const resultSection = document.getElementById("resultSection");

const predictionResult = document.getElementById("predictionResult");
const securityMessage = document.getElementById("securityMessage");


// =====================================
// ANALYZE EMAIL
// =====================================

emailForm.addEventListener("submit", async function(event) {

    // Stop page refresh
    event.preventDefault();

    const email = emailInput.value.trim();

    if (!email) {
        showError("Please enter email content.");
        return;
    }

    // Reset previous result
    errorBox.hidden = true;
    resultSection.hidden = true;
    loading.hidden = false;
    analyzeBtn.disabled = true;

    try {

        // Send email to Flask backend
        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                email: email
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        // Display prediction
        predictionResult.textContent = data.prediction;

        if (data.prediction === "Phishing Email") {

            predictionResult.className = "phishing-result";

        } else {

            predictionResult.className = "safe-result";

        }

        // Display security message
        securityMessage.textContent = data.message;

        // Display probabilities
        document.getElementById("phishingProbability").textContent =
            data.phishing_probability + "%";

        document.getElementById("safeProbability").textContent =
            data.safe_probability + "%";

        // Update progress bars
        document.getElementById("phishingBar").style.width =
            data.phishing_probability + "%";

        document.getElementById("safeBar").style.width =
            data.safe_probability + "%";

        // Display extracted features
        document.getElementById("urlCount").textContent =
            data.url_count;

        document.getElementById("keywordCount").textContent =
            data.keyword_count;

        document.getElementById("emailLength").textContent =
            data.email_length;

        // Show result
        resultSection.hidden = false;

    }

    catch (error) {

        showError(error.message);

    }

    finally {

        loading.hidden = true;
        analyzeBtn.disabled = false;

    }

});


// =====================================
// CLEAR BUTTON
// =====================================

clearBtn.addEventListener("click", function() {

    emailInput.value = "";

    resultSection.hidden = true;
    errorBox.hidden = true;
    loading.hidden = true;

    analyzeBtn.disabled = false;

    emailInput.focus();

});


// =====================================
// SHOW ERROR
// =====================================

function showError(message) {

    errorBox.textContent = message;
    errorBox.hidden = false;

}