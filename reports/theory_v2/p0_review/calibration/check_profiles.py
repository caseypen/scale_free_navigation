"""Read measured *summary* parameters, calculate dimensionless groups, flag clipping.
Offline reporting only. This does not fit parameters or change any configuration."""
import argparse, csv, json, math
from dataclasses import asdict
from scale_free_nav.dynamics import DriveParameters
from scale_free_nav.capabilities import UNIVERSAL_RANGES
def inspect(platform,source,phys,width,period,delay,age):
    report={"platform":platform,"source":source,"time_scale_s":phys.time_scale}
    values={**asdict(phys.dimensionless()),"aspect":width/phys.length}
    if not all(math.isfinite(v) and v>0 for v in (width,period)):
        raise ValueError("Width and period must be positive")
    report["raw"]=values
    report["aux_if_clipped"]={k:max(UNIVERSAL_RANGES[k][0],min(v,UNIVERSAL_RANGES[k][1])) for k,v in values.items()}
    report["out_of_range"]=[k for k in values if values[k]!=report["aux_if_clipped"][k]]
    report["dt_star"]=period/phys.time_scale
    for key,val in (("command_delay_star",delay),("observation_age_star",age)):
        if val is not None and not (math.isfinite(val) and val>=0):
            raise ValueError(key)
        report[key]=val/phys.time_scale if val is not None else None
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--example",action="store_true")
    g.add_argument("--csv")
    args=parser.parse_args()
    if args.example:
        from examples.deploy_three_robot_adapter import ROBOT_PROFILES
        for p in ROBOT_PROFILES.values():
            inspect(p.robot_key,"example_only_not_hardware",p.drive_parameters(),p.width_m,p.dt_s,None,None)
        return
    with open(args.csv,encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    if not rows: parser.error("No measured records. The template only contains a header.")
    for r in rows:
        if not r["calibration_id"] or not r["platform"]: parser.error("Missing platform or calibration_id")
        d=DriveParameters(*(float(r[k]) for k in ("loaded_length_m","reference_speed_mps","yaw_limit_radps","acceleration_mps2","braking_mps2","yaw_acceleration_radps2","linear_lag_s","angular_lag_s")))
        inspect(r["platform"],r["calibration_id"],d,float(r["loaded_width_m"]),float(r["control_period_s"]),float(r["command_delay_s"]),float(r["observation_age_s"]))
if __name__=="__main__": main()
