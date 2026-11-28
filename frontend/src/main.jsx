import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.jsx";
import News2You from "./News2You.jsx";
import ErrorBoundary from "./components/ErrorBoundary.jsx";
import "./styles.css";

// Two pages without a router dependency: /News2You (case-insensitive) is the
// news reader; everything else is the analysis dashboard.
const isNews2You = window.location.pathname.replace(/\/+$/, "").toLowerCase() === "/news2you";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <ErrorBoundary name={isNews2You ? "News2You" : "The dashboard"}>
      {isNews2You ? <News2You /> : <App />}
    </ErrorBoundary>
  </React.StrictMode>
);
