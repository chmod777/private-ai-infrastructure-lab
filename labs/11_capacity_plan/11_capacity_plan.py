
# %%
# EDIT HERE · all non-catalog inputs are planning assumptions
A = dict(users=100, requests_day=20, days_month=22, input_tokens=2000, output_tokens=500,
         annual_growth=.20, eur_per_usd=.92, api_in_usd=1, api_out_usd=5, seat_usd=25,
         staff_eur_h=75, external_share=0.0, contractor_eur_h=110,
         nodes=2, gpus_per_node=1, server_ex_gpu=8500, gpu=4500,
         shared_storage=3500, network_optics=1800, rack_fitout=0,
         server_u=2, shared_u=2, spare_u=12, spare_kw=4, design_kw_node=1.1,
         rack_area_m2=2.5, rack_u=42, floor_eur_m2_month=160,
         idle_w=210, loaded_w=720, busy_fraction=.45, shared_w=130,
         pue=1.45, eur_kwh=.18, support_fraction=.08, license_node_year=0,
         backup_month=90, connectivity_month=60, expected_incidents_month=2,
         hours_incident=3, releases_year=4, hours_release=12,
         expansion_year=3, added_nodes=1, refresh_year=5,
         cloud_vm_eur_h=1.25, cloud_hours_month=730, cloud_storage_network_month=180,
         api_app_month=95)
# Hours include all contributors, not elapsed calendar time. Enter an actual project schedule separately.
setup={"Design and sizing":24,"Procurement and rack installation":24,
       "OS, drivers, firmware and network":32,"Serving, RAG and access controls":56,
       "Performance tests and acceptance":32,"Documentation and training":16}
monthly={"Infrastructure operations per node":3,"Monitoring and security":6,
         "RAG content and quality tests":8,"Backups and recovery drills":3,
         "Capacity review and change management":3}
# Initial and monthly people-hours for integration, governance and ongoing support
other={"GPU cloud":(120,25),"API":(72,12),"Seats":(24,5)}
# Item, year (0 = every year), additional EUR. Replace placeholders with signed quotes.
extras=[]  # Example [("Second-site link",0,2400)]


# %%
import csv, json, math, shutil, html
from pathlib import Path
out=Path("dc_strategy_v2")
out.mkdir(exist_ok=True)
def save(file,rows):
    with (out/file).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def simulate(a):
    assert 0<=a["busy_fraction"]<=1 and 0<=a["external_share"]<=1 and a["pue"]>=1
    assert a["loaded_w"]>=a["idle_w"] and a["nodes"]>=1
    ledger,capacity=[],[]
    for y in range(1,6):
        def cost(name,amount,kind="Operations",option="On-site",allocated=0,hours=0):
            ledger.append(dict(year=y,option=option,category=kind,item=name,hours=hours,
                               spend=amount,allocated=allocated,full=amount+allocated))
        def work(name,h,option="On-site"):
            x=a["external_share"]
            cost(name,h*x*a["contractor_eur_h"],"Labor",option,h*(1-x)*a["staff_eur_h"],h)
        initial=a["nodes"]
        purchase=initial if y==1 else 0
        expansion=a["added_nodes"] if y==a["expansion_year"] else 0
        n=initial+(a["added_nodes"] if 0<a["expansion_year"]<=y else 0)
        refresh=initial if y==a["refresh_year"] else 0
        host=a["server_ex_gpu"]+a["gpu"]*a["gpus_per_node"]
        for reason,count in [("Initial",purchase),("Scale out",expansion),("Refresh",refresh)]:
            if count:
                cost(reason+" | chassis, CPU, RAM, NVMe, NIC, redundant PSU",count*a["server_ex_gpu"],"Hardware")
                cost(reason+" | accelerators",count*a["gpus_per_node"]*a["gpu"],"Hardware")
        if y==1:
            for k in ["shared_storage","network_optics","rack_fitout"]:cost(k,a[k],"Hardware")
            for k,h in setup.items():work(k,h)
        if expansion+refresh:work("Install, migrate, validate and roll back if needed",24*(expansion+refresh))
        for k,h in monthly.items():work(k,12*h*(n if "per node" in k else 1))
        work("Incidents and postmortems",12*a["expected_incidents_month"]*a["hours_incident"])
        work("Model, driver and runtime upgrades with regression tests",a["releases_year"]*a["hours_release"])
        watts=n*(a["idle_w"]+a["busy_fraction"]*(a["loaded_w"]-a["idle_w"]))+a["shared_w"]
        kwh=watts*8.76
        cost("IT power",kwh*a["eur_kwh"],"Energy")
        cost("Cooling and facility electrical losses",kwh*(a["pue"]-1)*a["eur_kwh"],"Energy")
        u=n*a["server_u"]+a["shared_u"]
        area=u/a["rack_u"]*a["rack_area_m2"]
        cost("Existing space share",0,"Facility",allocated=12*area*a["floor_eur_m2_month"])
        cost("Hardware support",(n*host+a["shared_storage"]+a["network_optics"])*a["support_fraction"])
        cost("Software subscriptions",n*a["license_node_year"])
        cost("Backup storage",12*a["backup_month"])
        cost("Incremental network services",12*a["connectivity_month"])
        for name,year,price in extras:
            if year in (0,y):cost(name,price,"Additional")
        users=math.ceil(a["users"]*(1+a["annual_growth"])**(y-1)-1e-8)
        q=users*a["requests_day"]*a["days_month"]*12
        peak=n*a["design_kw_node"]+a["shared_w"]/1000
        capacity.append(dict(year=y,users=users,requests=q,nodes=n,GPUs=n*a["gpus_per_node"],
            rack_U=u,allocated_m2=round(area,3),design_kW=round(peak,3),facility_kWh=round(kwh*a["pue"]),
            spare_check="QUOTE REQUIRED" if u>a["spare_u"] or peak>a["spare_kw"] else "Within U and kW budget"))
        for opt,(start,ops) in other.items():
            if y==1:work("Integration and acceptance",start,opt)
            work("Operations and governance",ops*12,opt)
        cost("Complete GPU VM rental",n*a["cloud_vm_eur_h"]*a["cloud_hours_month"]*12,option="GPU cloud")
        cost("Cloud storage and network",a["cloud_storage_network_month"]*12,option="GPU cloud")
        cost("Model usage",q*(a["input_tokens"]*a["api_in_usd"]+a["output_tokens"]*a["api_out_usd"])*a["eur_per_usd"]/1e6,option="API")
        cost("Application hosting",12*a["api_app_month"],option="API")
        cost("Named users",users*12*a["seat_usd"]*a["eur_per_usd"],option="Seats")
    return ledger,capacity
def total(rows,opt="On-site",years=3,key="full"):
    return sum(r[key] for r in rows if r["option"]==opt and r["year"]<=years)
ledger,cap=simulate(A)
save("ledger.csv",ledger)
save("capacity.csv",cap)
(out/"inputs.json").write_text(json.dumps([A,setup,monthly,other,extras],indent=2))
assert all(math.isclose(r["full"],r["spend"]+r["allocated"]) for r in ledger)
for row in cap: print(row)


# %%
pending=[
("Facilities","Check spare rack units, weight, depth, cable clearance, A/B feeds and cooling density. Quote PDU, UPS, HVAC, construction and installation if capacity is exhausted."),
("Hardware","Confirm complete server BOM, GPU count, interconnects, optics, delivery, warranty, spares and end-of-life disposal. Remove separate GPUs if bundled."),
("Operations","Price on-call coverage, major outages, escalations, vendor SLA, incident downtime and additional hires. Replace internal time allocations with new payroll where appropriate."),
("Scale up","Price additional cards, host upgrades, migration labor, power delta and retesting. Use year-specific extras for nonstandard purchases."),
("Continuity","Price secondary site, replication links, dual fabrics, off-site storage, standby capacity and disaster recovery exercises."),
("Model lifecycle","Review model license, provenance, red teaming, evaluation sets, rollback storage, index refresh, quality drift, compliance and audit retention."),
("Procurement","Confirm lead times, financing, price escalation, currency risk and residual value. Calendar delay is separate from person-hours."),
("Alternatives","Check enterprise terms, quotas, residency, exit costs, billable reasoning, retrieval, network egress and equivalent support. Seats may require a separate API contract.")]
save("quote_register.csv",[dict(owner=k,action=v,status="Review required") for k,v in pending])


# %%
import shutil

archive=shutil.make_archive("dc_strategy_v2","zip","dc_strategy_v2")
print(archive)
