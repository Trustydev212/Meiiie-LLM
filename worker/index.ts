import { Container } from "@cloudflare/containers";

export interface Env {
  MEIIIE_CONTAINER: DurableObjectNamespace<MeiiieContainer>;
  ASSETS: Fetcher;
}

export class MeiiieContainer extends Container {
  defaultPort = 8080;
  sleepAfter = "3m";
  enableInternet = false;
}

// Edge-cached model catalog so visitors loading the Neko Aurora UI do NOT wake the Container ($0)
const EDGE_PUBLIC_MODELS = {
  default_model_id: "meiiie-350m-v3",
  models: [
    {
      id: "meiiie-350m-v3",
      name: "Meiiie 350M v3 · Chặng 6B (SFT v10)",
      short_name: "350M v3 · 6B",
      tier: "free",
      tier_label: "Mới nhất · 5,46B tok",
      tagline: "Bản Chặng 6B (5,46B token sạch + SFT v10 Lõi Khôn & Duyên Ngầm, 86,7% đa lượt đáp ngắn), chạy 24/7 trên Cloudflare Containers.",
      params_label: "351M · FP16",
      speed_label: "Cloudflare Edge",
      available: true,
      is_default: true,
      status_label: "Sẵn sàng",
      size_mb: 702.3,
      has_fact_bank: false,
      loaded: true,
    },
  ],
  modes: [
    { id: "chat", label: "Trò chuyện", short_label: "Trò chuyện", description: "Hỏi đáp tiếng Việt tự nhiên." },
    { id: "poem", label: "Làm thơ lục bát", short_label: "Thơ lục bát", description: "Sáng tác thơ lục bát kèm chấm niêm luật." },
    { id: "essay", label: "Viết tản văn", short_label: "Tản văn", description: "Viết tản văn và lời chúc giàu hình ảnh Việt." },
    { id: "continue", label: "Viết tiếp đoạn văn", short_label: "Viết tiếp", description: "Viết nối tiếp từ câu mở đầu của bạn." },
  ],
  queue: { active: 0, waiting: 0, max_queue: 12 },
};

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    // 1. Serve /api/public/models at the Edge without waking the container
    if (url.pathname === "/api/public/models" && request.method === "GET") {
      return new Response(JSON.stringify(EDGE_PUBLIC_MODELS), {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "public, max-age=60",
        },
      });
    }

    // 2. Route live inference & health checks to the single warm container instance (max_instances = 1)
    if (url.pathname.startsWith("/api/")) {
      const id = env.MEIIIE_CONTAINER.idFromName("meiiie-primary");
      const stub = env.MEIIIE_CONTAINER.get(id);
      return stub.fetch(request);
    }

    // 3. Serve Neko Aurora UI straight from Cloudflare Workers Static Assets ($0)
    if (url.pathname === "/app" || url.pathname === "/app/") {
      const idxUrl = new URL("/app/index.html", url.origin);
      return env.ASSETS.fetch(new Request(idxUrl.toString(), request));
    }
    return env.ASSETS.fetch(request);
  },
};
