import { Component } from "react";

// Without a boundary, one panel throwing during render unmounts the whole
// app and leaves an empty page. This contains the failure to one section
// and shows the actual error, so it can be reported and fixed.
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error(`[NewsLens] ${this.props.name || "Section"} failed`, error, info?.componentStack);
  }

  componentDidUpdate(prevProps) {
    // New data (e.g. another event selected) gets a fresh attempt.
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="error-state">
        {this.props.name ? `${this.props.name} failed to display: ` : "Something failed to display: "}
        {String(this.state.error?.message || this.state.error)}
        <div className="digest-meta">Please report this message. The rest of the page still works.</div>
      </div>
    );
  }
}
