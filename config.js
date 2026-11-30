// Runtime API configuration.
// Local development automatically uses http://localhost:5003.
// For Vercel production, either set API_BASE_URL in Vercel Environment Variables
// (injected into this file during build via vercel.json) or set your Render URL below.
window.APP_CONFIG = window.APP_CONFIG || {
    API_BASE_URL: ""
};
