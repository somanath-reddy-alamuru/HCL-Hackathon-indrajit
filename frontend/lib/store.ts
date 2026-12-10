"use client";

import { useSyncExternalStore } from "react";
import type { AskResponse, Citation } from "./types";

// Page state lives at module level, not inside the page component, so it survives
// client-side navigation between tabs. A request that is still running when the user
// leaves a page keeps writing into the store, and the result is shown on return.

export type Store<T extends object> = {
  initial: T;
  get: () => T;
  set: (patch: Partial<T> | ((s: T) => Partial<T>)) => void;
  subscribe: (fn: () => void) => () => void;
};

export function createStore<T extends object>(initial: T): Store<T> {
  let state = initial;
  const subs = new Set<() => void>();
  return {
    initial,
    get: () => state,
    set: (patch) => {
      const p = typeof patch === "function" ? patch(state) : patch;
      state = { ...state, ...p };
      subs.forEach((fn) => fn());
    },
    subscribe: (fn) => {
      subs.add(fn);
      return () => {
        subs.delete(fn);
      };
    },
  };
}

export function useStore<T extends object>(store: Store<T>): T {
  return useSyncExternalStore(store.subscribe, store.get, () => store.initial);
}

type Answer = {
  resp: AskResponse | null;
  selected: Citation | null;
  loading: boolean;
  error: string;
};

const emptyAnswer: Answer = { resp: null, selected: null, loading: false, error: "" };

export const askStore = createStore<Answer & { question: string; asked: string }>({
  ...emptyAnswer,
  question: "",
  asked: "",
});

export const ASPECTS = ["objective", "methodology", "architecture", "datasets", "evaluation metrics", "results", "limitations"];

export const compareStore = createStore<Answer & { chosen: string[]; aspects: string[] }>({
  ...emptyAnswer,
  chosen: [],
  aspects: ASPECTS,
});

export const synthesisStore = createStore<Answer & { focus: string }>({ ...emptyAnswer, focus: "" });

export const libraryStore = createStore<{ busy: boolean; msg: { kind: "ok" | "bad"; text: string } | null }>({
  busy: false,
  msg: null,
});
