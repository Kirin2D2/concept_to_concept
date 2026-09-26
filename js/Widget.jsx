import * as React from "react";
import { createRender } from "@anywidget/react";
import ProgressiveDashboard from "./components/ProgressiveDashboard";
// Roboto font imports removed to fix 404 errors
import "./Widget.css";

const render = createRender(() => {
  // Add error boundary to catch any rendering issues
  try {
    return (
      <div id="widget">
        <ProgressiveDashboard />
      </div>
    );
  } catch (error) {
    console.error("Widget rendering error:", error);
    return (
      <div id="widget" style={{ padding: '20px', color: 'red' }}>
        <h3>Widget Error</h3>
        <p>There was an error rendering the widget: {error.message}</p>
        <p>Check the browser console for more details.</p>
      </div>
    );
  }
});

export default { render };