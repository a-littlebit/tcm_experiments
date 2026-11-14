CREATE CONSTRAINT tcm_formula_id IF NOT EXISTS ON (f:TCM_Formula) ASSERT f.formula_id IS UNIQUE;
CREATE CONSTRAINT tcm_herb_name IF NOT EXISTS ON (h:TCM_Herb) ASSERT h.name IS UNIQUE;
CREATE CONSTRAINT tcm_atom_id IF NOT EXISTS ON (a:TCM_Atom) ASSERT a.atom_id IS UNIQUE;
CREATE CONSTRAINT tcm_syndrome_id IF NOT EXISTS ON (s:TCM_Syndrome) ASSERT s.syndrome_id IS UNIQUE;
CREATE CONSTRAINT tcm_source_id IF NOT EXISTS ON (s:TCM_Source) ASSERT s.source_id IS UNIQUE;
CREATE INDEX tcm_herb_aliases IF NOT EXISTS FOR (h:TCM_Herb) ON (h.aliases);
// Neo4j 4.2 不支持关系属性索引（FOR ()-[r]-() ON (r.prop) 为 4.3+ 语法）。
// MATCHES 仅 2300 条、每证型最多 100 条，按 syndrome_id 定位后遍历即可，无需该索引。
