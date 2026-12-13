import AssistedPitchHeatmap from "./AssistedPitchHeatmap";
import React from "react";

import { useEffect, useState } from "react";
import ImageBounceHeatmap from "./ImageBounceHeatmap";

function number(value) {
  if (value === undefined || value === null ||
      String(value).trim() === "") return NaN;

  return Number(value);
}

function parsePoints(csv) {
  const [header, ...lines] =
    csv.replace(/^\uFEFF/, "").trim().split(/\r?\n/);

  const columns = header.split(",");

  const fields = ["frame", "x", "y", "confidence"];

  const indexes = fields.map(
    name => columns.indexOf(name)
  );

  if (indexes.slice(0, 3).some(i => i < 0)) {
    throw new Error("Unexpected trajectory CSV format");
  }

  return lines.filter(line => line.trim()).map(line => {
    const cells = line.split(",");

    return {
      frame: number(cells[indexes[0]]),
      x: number(cells[indexes[1]]),
      y: number(cells[indexes[2]]),
      confidence: number(cells[indexes[3]])
    };
  }).filter(p =>
    Number.isInteger(p.frame) &&
    Number.isFinite(p.x) &&
    Number.isFinite(p.y)
  );
}

class PitchPanelBoundary extends React.Component {
  constructor(props) { super(props); this.state = {error: null}; }
  static getDerivedStateFromError(error) { return {error}; }
  render() {
    if (this.state.error) return <p className="muted" role="alert">Assisted pitch panel unavailable: {String(this.state.error.message || this.state.error)}</p>;
    return this.props.children;
  }
}

export default function IntegratedBounceHeatmap({ dataset }) {
  const [analysis, setAnalysis] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;

    setAnalysis(null);
    setError("");

    async function load() {
      if (!dataset) return;

      const events = await Promise.all(
        dataset.events.map(async entry => {
          const response = await fetch(
            "/media/" + entry.asset + "points.csv"
          );

          if (!response.ok) {
            throw new Error(
              "Coordinates unavailable: " + entry.event
            );
          }

          const trajectory = parsePoints(
            await response.text()
          );

          return {
            event_id: entry.event,

            localization: {
              start_seconds: entry.start,
              end_seconds: entry.end
            },

            advanced: {
              trajectory,

              provisional_bounces:
                entry.bounce || [],

              top_provisional_bounce_frame:
                entry.top_frame ?? null,

              physical_contact_verified: false,

              coordinate_system: "source_image_pixels"
            }
          };
        })
      );

      if (!cancelled) {
        setAnalysis({
          source: {
            fps: dataset.video.fps,
            width: dataset.video.width,
            height: dataset.video.height
          },

          summary: {
            localized_deliveries: events.length
          },

          validation: {
            physical_bounce_accuracy_verified: false,
            independent_accuracy_verified: false
          },

          events
        });
      }
    }

    load().catch(err => {
      if (!cancelled) setError(err.message);
    });

    return () => {
      cancelled = true;
    };

  }, [dataset]);

  return (
    <section className="panel">
      <div className="eyebrow">
        INTEGRATED SPATIAL ANALYTICS
      </div>

      {error ? (
        <p className="muted">{error}</p>
      ) : analysis ? (
        <>
          <ImageBounceHeatmap analysis={analysis} />
          <PitchPanelBoundary key={dataset.id}>
            <div className="cricketvision-assisted">
              <AssistedPitchHeatmap analysis={analysis} datasetId={dataset.id} />
            </div>
          </PitchPanelBoundary>
        </>
      ) : (
        <p className="muted">
          Loading trajectory observations...
        </p>
      )}
    </section>
  );
}
