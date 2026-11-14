// 图谱增量能力演示（原型验证用，不是等价性证明）
// 这些查询是文件索引无法直接回答的，仅用于说明知识图谱的表达能力。
// 执行：在 Neo4j Browser 中逐条粘贴，或用 cypher() 调用。

// 1. 哪些方同时被 >=3 个证型推荐（跨证型共推方，便于观察泛方噪声）
MATCH (s:TCM_Syndrome)-[m:TCM_MATCHES]->(f:TCM_Formula)
WITH f, collect(s.name) AS syndromes, count(*) AS n, avg(m.total) AS avg_score
WHERE n >= 3
RETURN f.name AS 方名, n AS 证型数, round(avg_score, 3) AS 平均分, syndromes
ORDER BY n DESC, avg_score DESC
LIMIT 20;

// 2. 按药材反查方剂：含「半夏」且被古籍佐证的高分方
MATCH (f:TCM_Formula)-[:TCM_CONTAINS]->(h:TCM_Herb {name: '半夏'})
MATCH (s:TCM_Syndrome)-[m:TCM_MATCHES]->(f)
RETURN f.name AS 方名, f.source AS 出处, s.name AS 证型,
       m.rank AS 排名, round(m.total, 3) AS 总分
ORDER BY m.total DESC
LIMIT 25;

// 3. 典籍权威性分布（回应「古籍 = 有权威性的典籍来源」的定义）
MATCH (f:TCM_Formula)-[:TCM_SOURCED_FROM]->(src:TCM_Source)
RETURN src.kind AS 来源类型, count(f) AS 方剂数
ORDER BY 方剂数 DESC;

// 4. 禁忌路径：与「甘草」相反/相畏的药材，以及含这些药材对的方剂数
MATCH (a:TCM_Herb {name: '甘草'})-[r:TCM_INCOMPATIBLE_WITH|TCM_ANTAGONIZES]->(b:TCM_Herb)
RETURN type(r) AS 关系, b.name AS 相反相畏药, r.rule_id AS 规则
ORDER BY 关系, 相反相畏药;

// 5. 某证型的 top5 佐证方及其三路分数（与静态索引同源，用于人工核对）
MATCH (s:TCM_Syndrome {syndrome_id: 'S-01'})-[m:TCM_MATCHES]->(f:TCM_Formula)
RETURN m.rank AS 排名, f.name AS 方名, round(m.sem, 2) AS 语义,
       round(m.lex, 2) AS 词面, round(m.comp, 2) AS 组成,
       round(m.total, 3) AS 总分, m.reasons AS 命中理由
ORDER BY m.rank ASC
LIMIT 5;
