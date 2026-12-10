import type { Preset } from "../types";

type Values = Record<string, number | string>;

type Props = {
  presets: Preset[];
  selected: string;
  onSelect: (preset: Preset) => void;
  values: Values;
  onChange: (key: string, value: number | string) => void;
  onStart: () => void;
  onStop: () => void;
  running: boolean;
  error: string | null;
};

const FIELDS: { key: string; label: string; step?: number }[] = [
  { key: "steps", label: "steps", step: 10 },
  { key: "lr", label: "learning rate", step: 0.0001 },
  { key: "batch", label: "batch", step: 1 },
  { key: "hidden", label: "width", step: 8 },
  { key: "layers", label: "layers", step: 1 },
  { key: "heads", label: "heads", step: 1 },
  { key: "block", label: "context", step: 8 },
  { key: "seed", label: "seed", step: 1 },
];

export function ConfigPanel({ presets, selected, onSelect, values, onChange, onStart, onStop, running, error }: Props) {
  const preset = presets.find((p) => p.id === selected);
  const visible = FIELDS.filter((field) => values[field.key] !== undefined);

  return (
    <aside className="rail">
      <div className="group">
        <h2>Task</h2>
        {presets.map((item) => (
          <div
            key={item.id}
            className={`preset-card ${item.id === selected ? "active" : ""}`}
            onClick={() => onSelect(item)}
            role="button"
            tabIndex={0}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") onSelect(item);
            }}
          >
            <div className="name">{item.name}</div>
            <div className="meta">{item.dataset}</div>
          </div>
        ))}
        {preset ? <div className="meta" style={{ marginTop: 4 }}>{preset.description}</div> : null}
      </div>

      <div className="group">
        <h2>Configuration</h2>
        {visible.map((field) => (
          <div className="field" key={field.key}>
            <label htmlFor={`field-${field.key}`}>
              <span>{field.label}</span>
            </label>
            {field.key === "activation" || field.key === "optimizer" ? null : (
              <input
                id={`field-${field.key}`}
                type="number"
                step={field.step}
                value={values[field.key] as number}
                disabled={running}
                onChange={(event) => onChange(field.key, Number(event.target.value))}
              />
            )}
          </div>
        ))}

        <div className="field">
          <label htmlFor="field-activation">
            <span>activation</span>
          </label>
          <select
            id="field-activation"
            value={String(values.activation ?? "relu")}
            disabled={running}
            onChange={(event) => onChange("activation", event.target.value)}
          >
            <option value="relu">ReLU</option>
            <option value="tanh">Tanh</option>
            <option value="gelu">GELU</option>
            <option value="sigmoid">Sigmoid</option>
          </select>
        </div>

        <div className="field">
          <label htmlFor="field-optimizer">
            <span>optimizer</span>
          </label>
          <select
            id="field-optimizer"
            value={String(values.optimizer ?? "adam")}
            disabled={running}
            onChange={(event) => onChange("optimizer", event.target.value)}
          >
            <option value="adam">Adam</option>
            <option value="adamw">AdamW</option>
            <option value="sgd">SGD + momentum</option>
          </select>
        </div>
      </div>

      <div className="group">
        <div className="btn-row">
          <button className="btn" onClick={onStart} disabled={running}>
            {running ? "running" : "start run"}
          </button>
          <button className="btn ghost" onClick={onStop} disabled={!running}>
            stop
          </button>
        </div>
        {error ? <div className="error" style={{ marginTop: 12 }}>{error}</div> : null}
      </div>
    </aside>
  );
}
