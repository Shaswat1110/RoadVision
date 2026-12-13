import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { ErrorReport, Profile, Robustness } from "./artifacts";
import {
  type Analysis,
  type AnalysisPage,
  type ErrorImagePage,
  type Evaluation,
  type Sample,
  type SystemInfo,
  DEMO,
  postForm,
  query,
  request,
} from "./client";

export const isActive = (a: Analysis | undefined) =>
  a?.status === "queued" || a?.status === "running";

export const useEvaluation = () =>
  useQuery({
    queryKey: ["evaluation"],
    queryFn: () => request<Evaluation>("/api/evaluation"),
    staleTime: 60_000,
  });

const useReport = <T>(name: string) =>
  useQuery({
    queryKey: ["report", name],
    queryFn: () => request<T>(`/api/${name}`),
    staleTime: 60_000,
    retry: false,
  });
export const useErrorReport = () => useReport<ErrorReport>("errors");
export const useRobustness = () => useReport<Robustness>("robustness");
export const useProfile = () => useReport<Profile>("profile");

export const useSystem = () =>
  useQuery({
    queryKey: ["system"],
    queryFn: () => request<SystemInfo>("/api/system"),
    refetchInterval: 5000,
    enabled: !DEMO,
  });

export const useSamples = (seed: number, count = 6) =>
  useQuery({
    queryKey: ["samples", seed, count],
    queryFn: () => request<Sample[]>(`/api/samples${query({ seed, count })}`),
    staleTime: Infinity,
    placeholderData: keepPreviousData,
  });

/** Polls while a job is queued or running, then stops by itself. */
export const useAnalysis = (id: string | undefined) =>
  useQuery({
    queryKey: ["analysis", id],
    queryFn: () => request<Analysis>(`/api/analyses/${id}`),
    enabled: !!id,
    refetchInterval: (q) => (isActive(q.state.data) ? 500 : false),
  });

export interface HistoryFilter {
  q?: string;
  kind?: string;
  status?: string;
  model?: string;
  limit?: number;
  offset?: number;
}

export const useHistory = (filter: HistoryFilter) =>
  useQuery({
    queryKey: ["history", filter],
    queryFn: () => request<AnalysisPage>(`/api/analyses${query({ ...filter })}`),
    placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some(isActive) ? 1000 : false),
  });

export interface ErrorImageFilter {
  model: string;
  sort: string;
  order: string;
  contains?: string;
  min_value?: number;
  max_value?: number;
  limit?: number;
  offset?: number;
}

export const useErrorImages = (filter: ErrorImageFilter) =>
  useQuery({
    queryKey: ["error-images", filter],
    queryFn: () => request<ErrorImagePage>(`/api/errors/images${query({ ...filter })}`),
    placeholderData: keepPreviousData,
  });

type Fields = Parameters<typeof postForm>[1];

/** Creates an analysis and puts it in the cache, so its page opens without another request. */
export function useCreateAnalysis(kind: "image" | "video" | "comparison") {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (fields: Fields) => postForm<Analysis>(`/api/analyses/${kind}`, fields),
    onSuccess: (created) => {
      client.setQueryData(["analysis", created.id], created);
      void client.invalidateQueries({ queryKey: ["history"] });
    },
  });
}

export function useCancelAnalysis() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) =>
      request<Analysis>(`/api/analyses/${id}/cancel`, { method: "POST" }),
    onSettled: () => {
      void client.invalidateQueries({ queryKey: ["analysis"] });
      void client.invalidateQueries({ queryKey: ["history"] });
    },
  });
}

export function useDeleteAnalysis() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => request<void>(`/api/analyses/${id}`, { method: "DELETE" }),
    onSuccess: (_, id) => {
      client.removeQueries({ queryKey: ["analysis", id] });
      void client.invalidateQueries({ queryKey: ["history"] });
    },
  });
}
