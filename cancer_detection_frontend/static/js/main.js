/* Cancer Detection System - Main JavaScript File */

/**
 * Global function to show the loading overlay.
 * @param {string} message - The message to display on the overlay.
 */
function showLoading(message = 'Processing analysis...') {
    const overlay = document.getElementById('loadingOverlay');
    if (!overlay) return;

    const messageElement = overlay.querySelector('.loading-content p');
    if (messageElement) {
        messageElement.textContent = message;
    }
    overlay.classList.remove('d-none');
}

/**
 * Global function to hide the loading overlay.
 */
function hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    if (!overlay) return;

    overlay.classList.add('d-none');
}

/**
 * Global function to update the progress bar inside the loading overlay.
 * @param {number} percentage - The percentage to set the progress bar width to (0-100).
 */
function updateProgress(percentage) {
    const progressBar = document.getElementById('loadingProgress');
    if (progressBar) {
        progressBar.style.width = percentage + '%';
        progressBar.setAttribute('aria-valuenow', percentage);
    }
}

/**
 * Global function to show a Bootstrap alert message.
 * @param {string} message - The message content.
 * @param {string} type - The alert type (e.g., 'success', 'danger', 'info', 'warning').
 */
function showAlert(message, type = 'info') {
    const alertHtml = `
        <div class="alert alert-${type} alert-dismissible fade show" role="alert">
            <i class="fas fa-info-circle me-2"></i>
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
        </div>
    `;
    const container = document.querySelector('.main-container .container');
    if (container) {
        // Remove existing alerts before adding a new one
        const existingAlerts = container.querySelectorAll('.alert');
        existingAlerts.forEach(alert => alert.remove());
        container.insertAdjacentHTML('afterbegin', alertHtml);
    }
}

/**
 * Utility function to format a raw number as a percentage string.
 * @param {number} value - The numerical value (e.g., 0.85).
 * @returns {string} The formatted percentage string (e.g., '85%').
 */
function formatPercentage(value) {
    return `${(value * 100).toFixed(1)}%`;
}

/**
 * Utility function to format a raw number as a fixed-point string with one decimal place.
 * @param {number} value - The numerical value.
 * @returns {string} The formatted string (e.g., '85.1').
 */
function formatDecimal(value) {
    return value.toFixed(1);
}

/**
 * Utility function to format a date string.
 * @param {string} dateString - An ISO date string.
 * @returns {string} A user-friendly date format.
 */
function formatDate(dateString) {
    const options = { year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit' };
    return new Date(dateString).toLocaleDateString(undefined, options);
}

// Attach global event listeners once the DOM is fully loaded
document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // Initialize popovers
    const popoverTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="popover"]'));
    popoverTriggerList.map(function (popoverTriggerEl) {
        return new bootstrap.Popover(popoverTriggerEl);
    });
});