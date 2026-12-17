from IPython.display import display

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
opts=["On-site",*other]
summary=[]
for opt in opts:
    for y in (1,3,5):
        full=total(ledger,opt,y)
        summary.append(dict(option=opt,years=y,spend=round(total(ledger,opt,y,"spend")),allocated=round(total(ledger,opt,y,"allocated")),TCO=round(full),hours=total(ledger,opt,y,"hours"),EUR_request=round(full/sum(i["requests"] for i in cap[:y]),4)))
save("tco.csv",summary)
sens=[]
for name,changes in [("Reference",{}),("Energy +50%",dict(eur_kwh=1.5*A["eur_kwh"])),("Staff +25%",dict(staff_eur_h=A["staff_eur_h"]*1.25)),("Twice as many incidents",dict(expected_incidents_month=2*A["expected_incidents_month"])),("No expansion",dict(added_nodes=0)),("Outsourced labor",dict(external_share=1)),("New rack allowance",dict(rack_fitout=12000))]:
    l,_=simulate(dict(A,**changes))
    sens.append(dict(scenario=name,spend_3y=round(total(l,key="spend")),TCO_3y=round(total(l)),delta=round(total(l)-total(ledger))))
save("sensitivity.csv",sens)
for r in summary: print(r)


# %%
def table(rows):
    cell=lambda s:html.escape(str(s))
    return "<table><tr>"+"".join("<th>"+cell(k)+"</th>" for k in rows[0])+"</tr>"+"".join("<tr>"+"".join("<td>"+cell(v)+"</td>" for v in r.values())+"</tr>" for r in rows)+"</table>"
split={}
for r in ledger:
    if r["year"]<=3 and r["option"]=="On-site":
        k=r["category"]
        split[k]=split.get(k,0)+r["full"]
bars="".join(f'<p>{k} · €{v:,.0f}</p><div style="background:#098678;height:10px;width:{100*v/max(1,max(split.values()))}%"></div>' for k,v in sorted(split.items(),key=lambda i:-i[1]))
risk="Capacity exceeded. Obtain facility quotes before using these figures." if any(r["spare_check"]=="QUOTE REQUIRED" for r in cap) else "Rack units and power fit the planning envelope. Cooling, failover and throughput still require validation."
brief=f"""<!doctype html><meta charset="utf-8"><title>Existing DC · LLM decision</title>
<style>body{{margin:4% auto;max-width:980px;padding:0 3%;font:16px/1.5 system-ui;color:#122d47}}h1{{line-height:1.15}}h2,small{{color:#08766d}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #dce5ed;padding:7px;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#122d47;color:white}}section{{padding:15px;background:#e6f5f2}}@media print{{table,section{{break-inside:avoid}}}}</style>
<small>HASSEN SIAD / PRIVATE AI INFRASTRUCTURE LAB / 17 DEC 2026</small>
<h1>Should we host inference in our existing data center?</h1>
<section>Keep the BGP pilot read-only. Over three years the on-site scenario needs €{total(ledger,key='spend'):,.0f} in incremental spend and €{total(ledger,key='allocated'):,.0f} in allocated resources. Full cost is €{total(ledger):,.0f}. {risk}</section>
<h2>01 / What drives three-year cost?</h2>{bars}
<p>Hardware includes complete hosts, separately priced GPUs and shared equipment. Labor includes installation, maintenance, incidents, upgrades and scaling. Floor allocation excludes energy. Electricity includes PUE. All costs are illustrative, ex VAT.</p>
<h2>02 / Operating footprint</h2>{table(cap)}
<p>Annual demand growth {A['annual_growth']:.0%}. Electricity €{A['eur_kwh']}/kWh, PUE {A['pue']}. Internal labor €{A['staff_eur_h']}/h. Installation effort {sum(setup.values())} person-hours. Annual loaded time share {A['busy_fraction']:.0%}.</p>
<h2>03 / Financial screening in EUR</h2>{table(summary)}
<p>Spend includes new purchases and external labor. Allocated resources include internal hours and occupied space. EUR/request divides total economic cost by expected requests. Interactive seats are a different service. The GPU fleet is a scenario, not a certified sizing.</p>
<h2>04 / Sensitivity</h2>{table(sens)}
<h2>05 / Decision gates</h2>
<p>The T4 lab completed four requests in 7.83 seconds batched versus 19.54 seconds serially. The lab used 512 input and 64 output tokens. The cost scenario assumes {A['input_tokens']} in and {A['output_tokens']} out. Test representative arrivals and one-host failure before sizing.</p>
<p>The rule engine matched 12/12 synthetic peer checks. With retrieval, the 7B model corrected two of eight faults. Validate identity and scope, apply deterministic checks, suppress conflicting model output and require engineer review. No autonomous write access. Repeat vendor tests with independent prompts before procurement.</p>
<ul>"""+''.join(f"<li><b>{k}</b><br>{v}</li>" for k,v in pending)+"""</ul><p>Pricing references · <a href="https://developers.openai.com/api/docs/pricing">OpenAI API</a> · <a href="https://openai.com/business/pricing/">Business seats</a>. See inputs.json for assumptions and ledger.csv for each cost.</p>"""
(out/"decision.html").write_text(brief,encoding="utf-8")
archive=shutil.make_archive("DC_Strategy_v2","zip",out)
print(archive)


# %%

from IPython.display import display,HTML
display(HTML(brief))
print(archive)
