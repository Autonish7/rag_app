document.getElementById("upload-form").addEventListener("submit", async function (e) {
    e.preventDefault();

    const fileInput = document.getElementById("pdf-file");
    const file = fileInput.files[0];

    if (!file) {
        alert("Please select a PDF file before uploading.");
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch("/upload", { method: "POST", body: formData });
    const result = await response.json();

    alert(result.message);

    // Add uploaded file to dropdown
    const select = document.getElementById("doc-select");
    const opt = document.createElement("option");
    opt.value = file.name;
    opt.innerText = file.name;
    select.appendChild(opt);

    fileInput.value = ""; // reset the input
});


document.getElementById("chat-form").addEventListener("submit", async function (e) {
    e.preventDefault();

    const docId = document.getElementById("doc-select").value;
    if (!docId) {
        alert("Please select a document first.");
        return;
    }

    const message = document.getElementById("user-message").value;
    const chatBox = document.getElementById("chat-box");
    document.getElementById("loading").style.display = "block";

    const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            session_id: "session1",
            message: message,
            doc_id: docId
        })
    });

    const result = await response.json();
    document.getElementById("loading").style.display = "none";

    const answer = result.answer || "[No answer]";
    const keywords = result.keywords?.length ? result.keywords.join(", ") : "None";
    const sources = result.sources?.length ? result.sources.join(", ") : "Unknown";
    const evaluation = result.evaluation || "[Unable to evaluate]";

    // Append chat
    chatBox.innerHTML += `<div class="chat-turn"><p><b>You:</b> ${message}</p>`;
    chatBox.innerHTML += `<p><b>AI:</b> ${answer}</p>`;
    chatBox.innerHTML += `<p><b>Keywords:</b> ${keywords}</p>`;
    chatBox.innerHTML += `<p><b>Model evaluation:</b> ${evaluation}</p>`;
    chatBox.innerHTML += `<p><b>Source Documents:</b> ${sources}</p></div><hr/>`;

    chatBox.scrollTop = chatBox.scrollHeight;
    document.getElementById("user-message").value = "";
});




window.addEventListener("DOMContentLoaded", async () => {
    const response = await fetch("/documents");
    const docs = await response.json();
    const dashboard = document.getElementById('dashboard')

    const select = document.getElementById("doc-select");
    docs.forEach(doc => {
        const opt = document.createElement("option");
        opt.value = doc;
        opt.innerText = doc;
        select.appendChild(opt);
    });

    dashboard.addEventListener("click", function () {
        window.location.href = '/dashboard'
    })
});