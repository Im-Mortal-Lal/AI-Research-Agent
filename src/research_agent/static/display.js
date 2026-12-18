(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  root.ResearchDisplay = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function parseMaybe(value) {
    if (value && typeof value === "object") return value;
    if (typeof value !== "string") return null;
    const trimmed = value.trim();
    if (!trimmed || (trimmed[0] !== "{" && trimmed[0] !== "[")) return null;
    try {
      return JSON.parse(trimmed);
    } catch {
      return null;
    }
  }

  function isToolPayload(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return false;
    return ["ok", "empty", "rows", "stdout", "stderr", "pending_tool_calls", "tool_calls"].some(
      (key) => key in value,
    );
  }

  function summarizeArgs(name, args) {
    const data = parseMaybe(args) || (args && typeof args === "object" ? args : {});
    if (name === "sql_query") return String(data.query || "SQL query");
    if (name === "python_exec") return String(data.code || "Python snippet");
    if (name === "web_search" || name === "doc_search") return String(data.query || "Search");
    const lines = [];
    for (const [key, value] of Object.entries(data)) {
      if (value == null || typeof value === "object") continue;
      if (key === "id" || key === "type") continue;
      lines.push(`${key}: ${value}`);
    }
    return lines.join("\n");
  }

  function formatRows(data) {
    const columns = Array.isArray(data.columns) ? data.columns : [];
    const rows = Array.isArray(data.rows) ? data.rows : [];
    if (!rows.length) return data.error ? String(data.error) : "No rows.";
    if (columns.length <= 1 && rows.length === 1 && Array.isArray(rows[0]) && rows[0].length === 1) {
      return columns.length ? `${columns[0]}: ${rows[0][0]}` : String(rows[0][0]);
    }
    const header = columns.join(" · ");
    const body = rows
      .map((row) => (Array.isArray(row) ? row : [row]).map((cell) => (cell == null ? "" : String(cell))).join(" · "))
      .join("\n");
    return header ? `${header}\n${body}` : body;
  }

  function summarizeResult(name, content) {
    const data = parseMaybe(content);
    if (!data || typeof data !== "object") {
      return typeof content === "string" ? content.trim() : "";
    }
    if (Array.isArray(data)) {
      if (data.every((item) => item && item.name && item.args)) return formatCalls(data);
      return "";
    }
    if (data.ok === false && data.error) return String(data.error);
    if (name === "sql_query" || Array.isArray(data.rows)) return formatRows(data);
    if (name === "python_exec" || "stdout" in data || "result" in data) {
      const stdout = String(data.stdout || "").trim();
      if (stdout) return stdout;
      if (data.result != null && data.result !== "") return String(data.result);
      if (data.error) return String(data.error);
      return "No output.";
    }
    if (name === "doc_search" || (Array.isArray(data.results) && data.results[0] && data.results[0].citation)) {
      return (data.results || [])
        .map((hit) => [hit.citation, hit.text].filter(Boolean).join("\n"))
        .filter(Boolean)
        .join("\n\n");
    }
    if (name === "web_search" || (Array.isArray(data.results) && data.results[0] && (data.results[0].url || data.results[0].title))) {
      return (data.results || [])
        .map((hit) => [hit.title, hit.snippet, hit.url].filter(Boolean).join("\n"))
        .filter(Boolean)
        .join("\n\n");
    }
    for (const key of ["answer", "response", "message", "summary", "text", "content"]) {
      if (typeof data[key] === "string" && data[key].trim()) return data[key].trim();
    }
    if (isToolPayload(data)) return data.error ? String(data.error) : "Done.";
    return "";
  }

  function formatCalls(calls) {
    return calls
      .map((call) => {
        const body = summarizeArgs(call.name, call.args);
        return body ? `${call.name}\n${body}` : call.name;
      })
      .join("\n\n");
  }

  function summarizeUnknown(value) {
    if (Array.isArray(value)) {
      if (value.every((item) => item && typeof item === "object" && item.name)) return formatCalls(value);
      return "";
    }
    if (!value || typeof value !== "object") return "";
    const named = value.name && (value.args || value.query || value.code);
    if (named) return formatCalls([value]);
    return summarizeResult(value.name || "", value);
  }

  function stripBalancedJson(text) {
    let output = "";
    let index = 0;
    while (index < text.length) {
      const char = text[index];
      if (char !== "{" && char !== "[") {
        output += char;
        index += 1;
        continue;
      }
      const end = findBalancedEnd(text, index);
      if (end < 0) {
        output += text.slice(index);
        break;
      }
      const chunk = text.slice(index, end + 1);
      const parsed = parseMaybe(chunk);
      if (!parsed) {
        output += chunk;
      } else if (isToolPayload(parsed) || (Array.isArray(parsed) && parsed[0] && parsed[0].name)) {
        output += "";
      } else {
        output += summarizeUnknown(parsed) || "";
      }
      index = end + 1;
    }
    return output;
  }

  function findBalancedEnd(text, start) {
    const opener = text[start];
    const closer = opener === "{" ? "}" : "]";
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let index = start; index < text.length; index += 1) {
      const char = text[index];
      if (inString) {
        if (escaped) escaped = false;
        else if (char === "\\") escaped = true;
        else if (char === '"') inString = false;
        continue;
      }
      if (char === '"') {
        inString = true;
        continue;
      }
      if (char === opener) depth += 1;
      else if (char === closer) {
        depth -= 1;
        if (depth === 0) return index;
      }
    }
    return -1;
  }

  function summarizeToolDump(text) {
    const parts = [];
    const header = /(?:web_search|sql_query|python_exec|doc_search)\s*:/g;
    let match;
    while ((match = header.exec(text))) {
      let index = header.lastIndex;
      while (index < text.length && /\s/.test(text[index])) index += 1;
      if (text[index] !== "{") continue;
      const end = findBalancedEnd(text, index);
      if (end < 0) continue;
      const name = match[0].replace(/\s*:$/, "");
      const summary = summarizeResult(name, text.slice(index, end + 1));
      if (summary) parts.push(summary);
      header.lastIndex = end + 1;
    }
    if (parts.length) return parts.join("\n\n");
    const cleaned = stripBalancedJson(text.replace(/^Task [\w.-]+\.\s*/i, "").replace(/^Tool results:\s*/i, ""));
    return cleaned.trim();
  }

  function cleanAssistantText(text) {
    let source = String(text || "").replace(/\r\n/g, "\n").trim();
    if (!source) return "";
    if (/^(?:Task [\w.-]+\.\s*)?Tool results:/i.test(source)) {
      return summarizeToolDump(source);
    }
    const whole = parseMaybe(source);
    if (whole) {
      const summary = summarizeUnknown(whole);
      return summary || "";
    }
    source = source.replace(/```(?:json)?\s*([\s\S]*?)```/gi, (_, inner) => {
      const parsed = parseMaybe(String(inner).trim());
      if (!parsed) return _;
      const summary = summarizeUnknown(parsed);
      return summary ? `\n${summary}\n` : "";
    });
    source = stripBalancedJson(source);
    source = source.replace(/^[ \t]*(?:web_search|sql_query|python_exec|doc_search)\s*:\s*$/gm, "");
    source = source.replace(/\n{3,}/g, "\n\n").trim();
    return source;
  }

  function displayAssistant(text) {
    const cleaned = cleanAssistantText(text);
    if (cleaned) return cleaned;
    const trimmed = String(text || "").trim();
    if (!trimmed) return "";
    if (trimmed[0] === "{" || trimmed[0] === "[" || /^```json/i.test(trimmed) || /^Tool results:/i.test(trimmed)) {
      return "";
    }
    return trimmed;
  }

  return {
    parseMaybe,
    summarizeArgs,
    summarizeResult,
    cleanAssistantText,
    displayAssistant,
    formatCalls,
  };
});
