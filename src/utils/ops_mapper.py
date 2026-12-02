from collections import defaultdict

ops_to_category = {
    "1-10...1-99": "DIAGNOSTISCHE MASSNAHMEN",
    "3-03...3-99": "BILDGEBENDE DIAGNOSTIK",
    "5-01...5-99": "OPERATIONEN",
    "6-00...6-00": "MEDIKAMENTE",
    "8-01...8-99": "NICHT OPERATIVE THERAPEUTISCHE MASSNAHMEN",
    "9-26...9-99": "ERGÄNZENDE MASSNAHMEN",
    "1000-1999": "GROUP 1000-1999",
    "2000-2999": "GROUP 2000-2999",
    "3000-3999": "GROUP 3000-3999",
    "4000-4999": "GROUP 4000-4999",
    "5000-5999": "GROUP 5000-5999"
}

def map_ops_to_categories(ops_codes):
    category_count = defaultdict(int)

    def get_ops_range(ops_code):
        numeric_part = ops_code.split("-")[0]

        try:
            numeric_code = int(numeric_part)
        except ValueError:
            return None

        for range_str in ops_to_category.keys():
            if '...' in range_str:
                start_range, end_range = range_str.split("...")
                start_code = int(start_range.split('-')[0])
                end_code = int(end_range.split('-')[0])

                if start_code <= numeric_code <= end_code:
                    return range_str
            else:
                start_group, end_group = map(int, range_str.split("-"))
                if start_group <= numeric_code <= end_group:
                    return range_str

        return None

    for code in ops_codes:
        ops_range = get_ops_range(code)
        if ops_range:
            category_count[ops_range] += 1

    return dict(category_count)
