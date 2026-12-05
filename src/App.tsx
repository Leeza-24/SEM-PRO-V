
import { useEffect, useState } from "react";
import "./App.css";

type PossibleCondition = {
  condition: string;
  confidence: string;
};

type Scan = {
  t: string;
  crop: string;
  res: string;
  conf: string;
  classes: number;
  img: string;
  possibleConditions: PossibleCondition[];
};

type User = {
  name: string;
  email: string;
  pw: string;
  scans: Scan[];
};

function App() {
  const [users, setUsers] = useState<Record<string, User>>(() => {
    try {
      return JSON.parse(localStorage.getItem("cg_users") || "{}");
    } catch {
      return {};
    }
  });

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  const [page, setPage] = useState(
    location.hash.replace("#", "") || "login"
  );

  const [user, setUser] = useState<User | null>(() => {
    const session = localStorage.getItem("cg_session");

    try {
      const saved = JSON.parse(localStorage.getItem("cg_users") || "{}");
      return session ? saved[session] || null : null;
    } catch {
      return null;
    }
  });

  const [message, setMessage] = useState("");
  const [crop, setCrop] = useState("");
  const [image, setImage] = useState("");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [backendStatus, setBackendStatus] = useState<
    "checking" | "online" | "offline"
  >("checking");

  const [last, setLast] = useState<Scan | null>(null);

  const [cropName, setCropName] = useState("");
  const [cropType, setCropType] = useState("Cotton");
  const [area, setArea] = useState("");
  const [plantDate, setPlantDate] = useState("");

  const saveUsers = (data: Record<string, User>) => {
    setUsers(data);
    localStorage.setItem("cg_users", JSON.stringify(data));
  };

  const go = (next: string) => {
    location.hash = next;
    setPage(next);
    setMessage("");
  };

  useEffect(() => {
    const change = () => {
      const next =
        location.hash.replace("#", "") ||
        (user ? "dashboard" : "login");

      setPage(next);
    };

    window.addEventListener("hashchange", change);

    return () => window.removeEventListener("hashchange", change);
  }, [user]);

  useEffect(() => {
    if (!user && !["login", "register"].includes(page)) {
      go("login");
    }

    if (user && ["login", "register"].includes(page)) {
      go("dashboard");
    }

    if (page === "result" && !last) {
      go("scan");
    }
  }, [page, user, last]);

  const apiBase = (import.meta.env.VITE_API_URL || "/api").replace(
    /\/$/,
    ""
  );

  useEffect(() => {
    if (page !== "scan") return;

    let cancelled = false;
    let timer: number | undefined;

    const checkHealth = async () => {
      try {
        const res = await fetch(`${apiBase}/health`);
        if (!res.ok) throw new Error("not ready");
        if (!cancelled) {
          setBackendStatus("online");
        }
      } catch {
        if (!cancelled) {
          setBackendStatus("offline");
          timer = window.setTimeout(checkHealth, 3000);
        }
      }
    };

    setBackendStatus("checking");
    checkHealth();

    return () => {
      cancelled = true;
      if (timer !== undefined) {
        window.clearTimeout(timer);
      }
    };
  }, [page, apiBase]);

  // LOGIN
  const login = () => {
    const key = email.trim().toLowerCase();

    if (key.indexOf("@") < 1 || password.length < 6) {
      setMessage(
        "Enter a valid email and a password of at least 6 characters."
      );
      return;
    }

    const found = users[key];

    if (!found) {
      setMessage(
        "No account found for this email. Please register first."
      );
      return;
    }

    if (found.pw !== password) {
      setMessage("Incorrect password. Please try again.");
      return;
    }

    setUser(found);
    localStorage.setItem("cg_session", key);
    setPassword("");
    go("dashboard");
  };

  // REGISTRATION
  const register = () => {
    const key = email.trim().toLowerCase();

    if (!name.trim() || key.indexOf("@") < 1) {
      setMessage("Please enter your name and a valid email.");
      return;
    }

    if (password.length < 8) {
      setMessage("Password must be at least 8 characters.");
      return;
    }

    if (password !== confirmPassword) {
      setMessage("Passwords do not match.");
      return;
    }

    if (users[key]) {
      setMessage("This email is already registered. Please login.");
      return;
    }

    const updated = {
      ...users,
      [key]: {
        name: name.trim(),
        email: key,
        pw: password,
        scans: []
      }
    };

    saveUsers(updated);

    setName("");
    setEmail("");
    setPassword("");
    setConfirmPassword("");

    go("login");
    setMessage("Account created. Please login to continue.");
  };

  // LOGOUT
  const logout = () => {
    localStorage.removeItem("cg_session");

    setUser(null);
    setLast(null);
    setImage("");
    setImageFile(null);
    setEmail("");
    setPassword("");

    go("login");
  };

  // CONNECT TO FASTAPI BACKEND
  const predictCrop = async (file: File, cropType: string) => {
    const formData = new FormData();
    formData.append("file", file);

    const endpoint =
      cropType.toLowerCase() === "maize" ? "maize" : "cotton";
    let response: Response;

    try {
      response = await fetch(`${apiBase}/predict/${endpoint}`, {
        method: "POST",
        body: formData
      });
    } catch {
      throw new Error(
        "Cannot connect to the AI backend. Please start the backend server."
      );
    }

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      if (response.status >= 500 && !data?.detail) {
        throw new Error(
          "Cannot connect to the AI backend. Please start the backend server."
        );
      }

      const detail = data?.detail;
      const errorMessage =
        typeof detail === "string"
          ? detail
          : detail?.message || "Prediction failed. Please try again.";
      throw new Error(errorMessage);
    }

    return data;
  };

  // FORMAT CONFIDENCE
  const formatConfidence = (value: unknown): string => {
    const numberValue = Number(value);

    if (!Number.isFinite(numberValue)) {
      return "—";
    }

    const clamped = Math.min(100, Math.max(0, numberValue));
    return `${clamped.toFixed(2)}%`;
  };

  // ANALYZE LEAF USING REAL AI MODEL
  const analyze = async () => {
    if (!crop) {
      setMessage("Please select a crop first.");
      return;
    }

    if (!imageFile) {
      setMessage("Please upload a leaf photo first.");
      return;
    }

    if (!user) return;

    setIsAnalyzing(true);
    setMessage("Analyzing leaf image. Please wait...");

    try {
      const data = await predictCrop(imageFile, crop);

      const prediction =
        data.prediction ||
        data.top_prediction ||
        data.condition ||
        "Unknown";

      const confidence = formatConfidence(data.confidence);

      const rawConditions = Array.isArray(data.possible_conditions)
        ? data.possible_conditions
        : [];

      const possibleConditions: PossibleCondition[] =
        rawConditions.map((item: any) => {
          if (typeof item === "string") {
            return {
              condition: item,
              confidence: "—"
            };
          }

          return {
            condition:
              item.condition ||
              item.class_name ||
              item.class ||
              item.label ||
              item.name ||
              "Unknown",

            confidence:
              item.confidence !== undefined
                ? formatConfidence(item.confidence)
                : "—"
          };
        });

      if (possibleConditions.length === 0) {
        possibleConditions.push({
          condition: String(prediction),
          confidence
        });
      }

      const result: Scan = {
        t: new Date().toLocaleDateString("en-GB", {
          day: "numeric",
          month: "short"
        }),

        crop,

        res: String(prediction),

        conf: confidence,

        classes: crop === "Cotton" ? 7 : 4,

        img: image,

        possibleConditions
      };

      const updatedUser = {
        ...user,
        scans: [result, ...user.scans]
      };

      setUser(updatedUser);

      saveUsers({
        ...users,
        [user.email]: updatedUser
      });

      setLast(result);
      setMessage("");
      go("result");

    } catch (error) {
      setMessage(
        error instanceof Error
          ? error.message
          : "Unable to analyze image. Please try again."
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  // ADD CROP
  const addCrop = () => {
    if (!cropName.trim() || !area || !plantDate) {
      setMessage("Please complete all crop information.");
      return;
    }

    const saved = JSON.parse(
      localStorage.getItem("cg_crop_details") || "[]"
    );

    saved.push({
      cropName,
      cropType,
      area,
      plantDate
    });

    localStorage.setItem(
      "cg_crop_details",
      JSON.stringify(saved)
    );

    setCropName("");
    setArea("");
    setPlantDate("");

    go("dashboard");
  };

  const scans = user?.scans || [];

  const healthy = scans.filter(
    s => s.res.toLowerCase() === "healthy"
  ).length;

  // LOGIN PAGE
  if (page === "login") {
    return (
      <div className="auth">
        <div className="card auth-card center">
          <div className="badge">🌿</div>

          <div className="brand">CropGuard AI</div>

          <p className="mut">
            AI-powered crop disease detection
          </p>

          <div className="auth-inner">
            <h3>Welcome Back</h3>

            <p className="mut">
              Login to monitor your crops and detect diseases.
            </p>

            {message && (
              <div className="msg ok">{message}</div>
            )}

            <label>Email</label>

            <input
              type="email"
              placeholder="Enter your email"
              value={email}
              onChange={e => setEmail(e.target.value)}
            />

            <label>
              Password{" "}
              <span
                className="link"
                onClick={() =>
                  setMessage(
                    "Password reset is not connected in this prototype."
                  )
                }
              >
                Forgot password?
              </span>
            </label>

            <div className="pw">
              <input
                type={showPassword ? "text" : "password"}
                placeholder="Enter your password"
                value={password}
                onChange={e => setPassword(e.target.value)}
              />

              <span
                onClick={() => setShowPassword(!showPassword)}
              >
                👁
              </span>
            </div>

            {message && !message.startsWith("Account") && (
              <div className="msg err">{message}</div>
            )}

            <button className="btn full" onClick={login}>
              Login
            </button>
          </div>

          <p className="mut">
            Don’t have an account?{" "}
            <span
              className="link"
              onClick={() => go("register")}
            >
              Create an account
            </span>
          </p>

          <p className="mut">
            Protect your crops with AI 🌱
          </p>
        </div>
      </div>
    );
  }

  // REGISTER PAGE
  if (page === "register") {
    return (
      <div className="auth">
        <div className="card auth-card">
          <div className="center">
            <div className="badge">🌿</div>

            <div className="brand">CropGuard AI</div>

            <p className="mut">Create your account</p>
          </div>

          <label>Full name</label>

          <input
            placeholder="Enter your name"
            value={name}
            onChange={e => setName(e.target.value)}
          />

          <label>Email</label>

          <input
            type="email"
            placeholder="Enter your email"
            value={email}
            onChange={e => setEmail(e.target.value)}
          />

          <label>Password</label>

          <div className="pw">
            <input
              type={showPassword ? "text" : "password"}
              placeholder="Minimum 8 characters"
              value={password}
              onChange={e => setPassword(e.target.value)}
            />

            <span
              onClick={() => setShowPassword(!showPassword)}
            >
              👁
            </span>
          </div>

          <label>Confirm password</label>

          <input
            type="password"
            placeholder="Repeat your password"
            value={confirmPassword}
            onChange={e => setConfirmPassword(e.target.value)}
          />

          {message && (
            <div className="msg err">{message}</div>
          )}

          <button className="btn full" onClick={register}>
            Register
          </button>

          <p className="mut center">
            Already have an account?{" "}
            <span
              className="link"
              onClick={() => go("login")}
            >
              Login
            </span>
          </p>
        </div>
      </div>
    );
  }

  // MAIN APPLICATION
  return (
    <div className="app">

      <aside className="side">
        <div className="brand side-brand">
          🌿 CropGuard AI
        </div>

        <a
          className={page === "dashboard" ? "on" : ""}
          onClick={() => go("dashboard")}
        >
          Dashboard
        </a>

        <a
          className={page === "add" ? "on" : ""}
          onClick={() => go("add")}
        >
          Add Crop
        </a>

        <a
          className={
            page === "scan" || page === "result" ? "on" : ""
          }
          onClick={() => go("scan")}
        >
          New Scan
        </a>

        <a onClick={logout}>Logout</a>

        <div className="note">
          Signed in as {user?.email}
        </div>
      </aside>

      <main className="main">

        {/* DASHBOARD */}
        {page === "dashboard" && user && (
          <>
            <div className="top">
              <div>
                <h1>Welcome back, {user.name} 👋</h1>

                <span className="mut">
                  Here’s what’s happening with your crops.
                </span>
              </div>

              <button
                className="btn"
                onClick={() => go("add")}
              >
                + Add Crop
              </button>
            </div>

            <div className="grid">
              <Stat
                icon="🌱"
                label="Total Crops"
                value={2}
              />

              <Stat
                icon="🔍"
                label="Total Scans"
                value={scans.length}
              />

              <Stat
                icon="✅"
                label="Healthy"
                value={healthy}
              />

              <Stat
                icon="⚠️"
                label="Alerts"
                value={scans.length - healthy}
                warning
              />
            </div>

            <div className="card section">
              <h3>My Crops</h3>

              <div className="crops">

                <div className="crop">
                  <div className="pic">🌽</div>

                  <div>
                    <b>Maize</b>
                    <br />

                    <span className="mut">
                      4 classes supported
                    </span>

                    <br />

                    <span
                      className="link"
                      onClick={() => {
                        setCrop("Maize");
                        go("scan");
                      }}
                    >
                      Scan now →
                    </span>
                  </div>
                </div>

                <div className="crop">
                  <div className="pic">☁️</div>

                  <div>
                    <b>Cotton</b>
                    <br />

                    <span className="mut">
                      7 classes supported
                    </span>

                    <br />

                    <span
                      className="link"
                      onClick={() => {
                        setCrop("Cotton");
                        go("scan");
                      }}
                    >
                      Scan now →
                    </span>
                  </div>
                </div>

              </div>
            </div>

            <div className="card section">
              <h3>Recent scans</h3>

              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Crop</th>
                      <th>Result</th>
                      <th>Confidence</th>
                    </tr>
                  </thead>

                  <tbody>
                    {scans.slice(0, 5).map((s, i) => (
                      <tr key={i}>
                        <td>{s.t}</td>
                        <td>{s.crop}</td>

                        <td>
                          <span
                            className={`tag ${
                              s.res.toLowerCase() === "healthy"
                                ? ""
                                : "bad"
                            }`}
                          >
                            {s.res}
                          </span>
                        </td>

                        <td>{s.conf}</td>
                      </tr>
                    ))}

                    {scans.length === 0 && (
                      <tr>
                        <td colSpan={4} className="mut">
                          No scans yet. Scan your first leaf to see
                          results here.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {/* ADD CROP */}
        {page === "add" && (
          <>
            <h1>Add New Crop</h1>

            <p className="mut">
              Add your crop details and upload an image to start
              monitoring.
            </p>

            <div className="card section">
              <h3>Crop Information</h3>

              <label>Crop Name *</label>

              <input
                placeholder="e.g. My cotton field"
                value={cropName}
                onChange={e => setCropName(e.target.value)}
              />

              <label>Crop Type *</label>

              <select
                value={cropType}
                onChange={e => setCropType(e.target.value)}
              >
                <option>Cotton</option>
                <option>Maize</option>
              </select>

              <label>Area (acres) *</label>

              <input
                type="number"
                placeholder="e.g. 2.5"
                value={area}
                onChange={e => setArea(e.target.value)}
              />

              <label>Planting Date *</label>

              <input
                type="date"
                value={plantDate}
                onChange={e => setPlantDate(e.target.value)}
              />

              {message && (
                <div className="msg err">{message}</div>
              )}

              <div className="row">
                <button
                  className="btn ghost"
                  onClick={() => go("dashboard")}
                >
                  Cancel
                </button>

                <button
                  className="btn"
                  onClick={addCrop}
                >
                  Add Crop
                </button>
              </div>
            </div>
          </>
        )}

        {/* NEW SCAN */}
        {page === "scan" && (
          <>
            <div className="kick">
              AI DISEASE DETECTION
            </div>

            <h1>New Crop Scan</h1>

            <p className="mut">
              Upload a clear leaf image and let CropGuard AI
              analyze your crop.
            </p>

            <div className="card section">
              {backendStatus === "online" && (
                <div className="msg ok">
                  AI backend connected and ready.
                </div>
              )}
              {backendStatus === "checking" && (
                <div className="msg ok">
                  Checking AI backend connection...
                </div>
              )}
              {backendStatus === "offline" && (
                <div className="msg err">
                  AI backend is offline or still loading models (~15s on
                  startup). Start it with Start-CropGuard.bat or
                  uvicorn—rechecking automatically...
                </div>
              )}

              <h3>1. Select Your Crop</h3>

              <select
                value={crop}
                onChange={e => setCrop(e.target.value)}
              >
                <option value="">Select a crop</option>
                <option>Maize</option>
                <option>Cotton</option>
              </select>

              <h3 className="subhead">
                2. Upload Leaf Image
              </h3>

              <p className="mut">
                Take a clear photo of the affected leaf or upload
                an existing image.
              </p>

              <label className="drop">
                {image ? (
                  <img src={image} alt="Leaf preview" />
                ) : (
                  <span className="mut">
                    <b>Upload or Take Leaf Photo</b>
                    <br />
                    JPG, JPEG or PNG
                  </span>
                )}

                <input
                  type="file"
                  accept="image/jpeg,image/png"
                  onChange={e => {
                    const file = e.target.files?.[0];

                    if (file) {
                      setImageFile(file);
                      setImage(URL.createObjectURL(file));
                      setMessage("");
                    }
                  }}
                />
              </label>

              {message && (
                <div className="msg err">{message}</div>
              )}

              <button
                className="btn full"
                onClick={analyze}
                disabled={isAnalyzing}
              >
                {isAnalyzing ? "Analyzing..." : "Analyze Leaf"}
              </button>

              <p className="note">
                AI predictions are suggestions. Verify the result
                with visible symptoms or an agricultural expert.
              </p>
            </div>
          </>
        )}

        {/* RESULT PAGE */}
        {page === "result" && last && (
          <>
            <div className="kick">
              SCAN RESULT
            </div>

            <h1>
              {last.crop} – {last.res}
            </h1>

            <p className="mut">
              Scanned on {last.t}
            </p>

            <div className="card res section">

              <div>
                <img
                  src={last.img}
                  alt="Scanned leaf"
                />
              </div>

              <div>
                <span
                  className={`tag ${
                    last.res.toLowerCase() === "healthy"
                      ? ""
                      : "bad"
                  }`}
                >
                  {last.res.toLowerCase() === "healthy"
                    ? "Healthy"
                    : "Possible condition"}
                </span>

                <p className="mut result-text">
                  Top prediction (1 of {last.classes} classes)
                </p>

                <span className="mut">
                  Confidence
                </span>

                <div className="bar">
                  <i
                    style={{
                      width:
                        last.conf === "—" ? "0%" : last.conf
                    }}
                  />
                </div>

                <b>{last.conf}</b>

                <h3 className="subhead">
                  Possible Conditions
                </h3>

                <ul>
                  {last.possibleConditions.map((item, index) => (
                    <li key={index}>
                      {item.condition}
                      {item.confidence !== "—" &&
                        ` — ${item.confidence}`}
                    </li>
                  ))}
                </ul>

                <p className="guidance">
                  This is an AI-based prediction, not a confirmed
                  diagnosis. Verify the result before taking
                  treatment action.
                </p>
              </div>
            </div>

            <div className="row left">
              <button
                className="btn"
                onClick={() => {
                  setImage("");
                  setImageFile(null);
                  setLast(null);
                  go("scan");
                }}
              >
                New Scan
              </button>

              <button
                className="btn ghost"
                onClick={() => go("dashboard")}
              >
                Back to Dashboard
              </button>
            </div>
          </>
        )}

      </main>
    </div>
  );
}

// DASHBOARD STAT CARD
function Stat({
  icon,
  label,
  value,
  warning = false
}: {
  icon: string;
  label: string;
  value: number;
  warning?: boolean;
}) {
  return (
    <div className="card stat">
      <div className={`ic ${warning ? "w" : ""}`}>
        {icon}
      </div>

      <div>
        <span className="mut">{label}</span>
        <b>{value}</b>
      </div>
    </div>
  );
}

export default App;
