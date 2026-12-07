const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const predictButton = document.getElementById("predictButton");
const result = document.getElementById("result");

let previewUrl = null;

// Display the selected image
imageInput.addEventListener("change", () => {

    const file = imageInput.files[0];

    result.textContent = "";

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    if (file) {
        previewUrl = URL.createObjectURL(file);
        imagePreview.src = previewUrl;
        imagePreview.hidden = false;
    } else {
        imagePreview.hidden = true;
    }
});


// Send the image to the Flask API
predictButton.addEventListener("click", async () => {

    const file = imageInput.files[0];

    // Validate image selection
    if (!file) {
        result.textContent = "Please select an image.";
        result.className = "error";
        return;
    }

    // Prepare the request
    const formData = new FormData();
    formData.append("image", file);

    result.textContent = "Classifying image...";
    result.className = "";
    predictButton.disabled = true;
    imageInput.disabled = true;

    try {

        // Send POST request
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        if (!response.headers.get("content-type")?.includes("application/json")) {
        throw new Error("The server could not complete the prediction.");
        }

        const data = await response.json();

        // Check for server errors
        if (!response.ok) {
            throw new Error(data.error);
        }

        // Display prediction
        result.textContent =
            `${data.prediction} - ${data.confidence}% confidence`;

        result.className = "success";

    } catch (error) {

        result.textContent = error.message;
        result.className = "error";

    } finally {

        predictButton.disabled = false;
        imageInput.disabled = false;

    }
});