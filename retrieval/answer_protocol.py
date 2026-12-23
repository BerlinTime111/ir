"""Output protocol and conservative deterministic serialization, without labels."""
from __future__ import annotations
from datetime import date
import re

PROTOCOL_SCHEMA = '''Return only compact JSON with these keys:
{"target_type":"requested object type",
"fields":[{"name":"requested_field","value":"complete short answer","evidence_ids":["e..."]}],
"supporting_evidence_ids":[],"unresolved_clues":[]}.
OUTPUT RULES:
1. Include ONLY the final output fields explicitly requested by the question, in
   requested order. Clues describe constraints; do not output their values as
   additional fields. If asked to identify an individual, output that person's
   name only. If asked for a name AND country/date, include all requested fields.
2. A person's first and last name form ONE field named full_name with the complete
   name, including any supported middle names required by the question. Do not
   split first_name and last_name. A calendar date forms ONE field named date;
   use an unambiguous month-name date. Never invent a missing day or month.
3. Choose the minimum original source units needed to support the answer. Each
   field needs 1-2 evidence IDs. Reuse IDs across fields when appropriate. Across
   ALL fields and supporting_evidence_ids, the union MUST contain at most FIVE
   distinct IDs. Do not list every related passage or every occurrence of a name.
   Keep supporting_evidence_ids empty unless an extra unit is essential.
4. Do not reproduce quoted passages or explanations. At most three unresolved
   clues, each at most 100 characters. Before submitting, count distinct evidence
   IDs and check the requested fields. The program copies original units verbatim.
5. If no supported target can be identified, return fields:[] and
   supporting_evidence_ids:[]; do not invent values to satisfy the schema.
'''

MONTHS={name.lower():i for i,name in enumerate(('January','February','March','April','May','June','July','August','September','October','November','December'),1)}
MONTHS.update({name[:3]:i for name,i in list(MONTHS.items())})
MONTHS['sept']=9
FIRST={'first_name','given_name','firstname'}
MIDDLE={'middle_name','middlename'}
LAST={'last_name','surname','family_name','lastname'}

def key(value):return re.sub(r'[\s-]+','_',value.strip().lower())

def calendar_date(value):
    """Only complete unambiguous English month-name or ISO dates; no guessing."""
    value=value.strip()
    clean=re.sub(r'(?<=\d)(?:st|nd|rd|th)\b','',value,flags=re.I)
    match=re.fullmatch(r'(\d{1,2})\s+([A-Za-z]+)\.?[,]?\s+(\d{4})',clean)
    if match:
        day,month,year=match.groups();month=MONTHS.get(month.lower())
    else:
        match=re.fullmatch(r'([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})',clean)
        if match:
            month,day,year=match.groups();month=MONTHS.get(month.lower())
        else:
            match=re.fullmatch(r'(\d{4})-(\d{2})-(\d{2})',clean)
            if not match:return value
            year,month,day=match.groups()
    if month is None:return value
    try:return date(int(year),int(month),int(day)).strftime('%d/%m/%Y')
    except ValueError:return value

def render_fields(fields, question=''):
    """No field removal, new facts, citation changes, or label-dependent mappings."""
    out=[];i=0
    explicit=bool(re.search(r'yyyy.mm.dd|mm.dd.yyyy|dd.mm.yyyy|iso[- ]?8601',question,re.I))
    while i<len(fields):
        field=fields[i];name=key(field['name']);value=field['value'].strip()
        if name in FIRST:
            j=i+1;parts=[value]
            if j<len(fields) and key(fields[j]['name']) in MIDDLE:
                parts.append(fields[j]['value'].strip());j+=1
            if j<len(fields) and key(fields[j]['name']) in LAST:
                parts.append(fields[j]['value'].strip());out.append(' '.join(parts));i=j+1;continue
        # Exact contiguous day/month/year components, in any order.
        if not explicit and i+2<len(fields) and {key(f['name']) for f in fields[i:i+3]}=={'day','month','year'}:
            parts={key(f['name']):f['value'].strip() for f in fields[i:i+3]}
            month=MONTHS.get(parts['month'].lower().rstrip('.'),parts['month'])
            try:value=date(int(parts['year']),int(month),int(parts['day'])).strftime('%d/%m/%Y')
            except (ValueError,TypeError):pass
            else:out.append(value);i+=3;continue
        if not explicit and ('date' in name or name in ('dob','birthday')):
            value=calendar_date(value)
        out.append(value);i+=1
    return '; '.join(out)
