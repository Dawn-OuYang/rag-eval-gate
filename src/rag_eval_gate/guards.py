def find_question_leaks(chunks, bench):
    leaks = []
    for item in bench:
        q = item.question.strip()
        if not q:
            continue
        for chunk in chunks:
            if q in chunk.text or q in chunk.passage:
                leaks.append((item.qid, chunk.chunk_id))
    return leaks
