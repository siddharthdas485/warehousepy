import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../utils/api";

const defaultConfig = {
  width: 12,
  height: 10,
  n_obstacles: 18,
  n_packages: 6,
  max_steps: 220,
  seed: 7,
  speed: 120,
  auto_run: false,
  show_trail: true,
  agent_type: "Smart Rule-Based Agent"
};

export function useSimulation() {
  const [config, setConfig] = useState(defaultConfig);
  const [data, setData] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    const state = await api.status();
    setData(state);
  }, []);

  const initialize = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const next = await api.initialize(config);
      setData(next);
      setIsRunning(false);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [config]);

  const step = useCallback(
    async (manualAction = null) => {
      if (loading) return;
      setLoading(true);
      try {
        const next = await api.step(manualAction);
        setData(next);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    },
    [loading]
  );

  const runFull = useCallback(async () => {
    if (!data) {
      setLoading(true);
      try {
        const next = await api.initialize(config);
        setData(next);
        setIsRunning(true);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
      return;
    }
    if (data?.status?.done) {
      setLoading(true);
      try {
        const next = await api.reset(false);
        setData(next);
        setIsRunning(true);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
      return;
    }
    setIsRunning((v) => !v);
  }, [config, data]);

  const reset = useCallback(async (newLayout = false) => {
    setLoading(true);
    try {
      const next = await api.reset(newLayout);
      setData(next);
      setIsRunning(false);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh().catch(() => {});
  }, [refresh]);

  useEffect(() => {
    if (!data || data?.status?.done || (!config.auto_run && !isRunning)) return undefined;
    const timer = setTimeout(() => {
      step();
    }, Number(config.speed || 120));
    return () => clearTimeout(timer);
  }, [config.auto_run, config.speed, data, isRunning, step]);

  useEffect(() => {
    if (data?.status?.done && isRunning) {
      setIsRunning(false);
    }
  }, [data?.status?.done, isRunning]);

  const history = useMemo(() => data?.history || [], [data]);

  return {
    config,
    setConfig,
    data,
    history,
    loading,
    isRunning,
    error,
    initialize,
    step,
    runFull,
    reset
  };
}
