import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./index.css";

interface ErrorBoundaryState {
  error: Error | null;
}

class AppErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div
          style={{
            height: "100vh",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            gap: 12,
            background: "#141416",
            color: "#ececf0",
            padding: 24,
            textAlign: "center",
          }}
        >
          <h1 style={{ margin: 0, fontSize: 18 }}>Se produjo un error inesperado en la interfaz</h1>
          <p style={{ margin: 0, maxWidth: 520, color: "#b8b8c2", fontSize: 13 }}>
            Tus fotografías originales y el catálogo SQLite permanecen intactos. Puedes recargar la vista para continuar trabajando.
          </p>
          <pre
            style={{
              background: "#1e1e21",
              border: "1px solid #36363c",
              padding: 10,
              borderRadius: 4,
              fontSize: 11,
              maxWidth: 640,
              overflow: "auto",
            }}
          >
            {this.state.error.message}
          </pre>
          <button
            type="button"
            className="ml-btn ml-btn-primary"
            onClick={() => window.location.reload()}
          >
            Recargar MaraLens
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  </React.StrictMode>
);
