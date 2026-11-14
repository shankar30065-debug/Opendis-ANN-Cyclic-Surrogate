# Mode-B rollout error on the 8 VALIDATION runs for saved v9 run folders (for choosing the loss without the test set).
import sys, json, numpy as np, torch, ann_monotonic as v9
runs = v9.load_runs(sys.argv[1]); itr, iva, ite = v9.cell_grouped_split(runs); val = [runs[i] for i in iva]
for d in sys.argv[2:]:
    s = json.load(open(f"{d}/stats.json"))
    F = v9.Features(s["drop"], bool(s["use_dt"]), s["EP_MAX"], s["DT_LOG_MEAN"], s["DT_LOG_STD"])
    dp = v9.mlp(len(F.cols), 5, v9.DP_HIDDEN); dp.load_state_dict(torch.load(f"{d}/dpnet.pt")); dp.eval()
    rho = v9.mlp(len(F.cols) + int(F.use_dt), 1, v9.RHO_HIDDEN); rho.load_state_dict(torch.load(f"{d}/rhonet.pt")); rho.eval()
    ep, lr, _ = v9.rollout(dp, rho, F, val, np.array(s["Y_dp_std"]), s["Y_rho_std"], "B")
    m = v9.rollout_errors(val, ep, lr).drop(columns="stem").mean()
    print(f"{d:22s} VAL ModeB ep={100*m.ep_mean_nofloor:6.2f}%  floor={100*m.ep_mean_floor:6.2f}%  /final={100*m.ep_mean_by_final:5.2f}%  rho={100*m.rho_mean:5.2f}%", flush=True)
