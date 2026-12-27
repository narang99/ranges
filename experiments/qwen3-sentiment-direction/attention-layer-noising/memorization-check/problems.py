"""Fresh GSM-style word problems written for this test (not from GSM8K), with answers computed in code."""
import json

P = []
def add(q, a): P.append({"question": q, "answer": a})

add("Priya bakes 3 trays of muffins with 14 muffins on each tray. She gives 9 muffins to her neighbour. How many muffins does she have left?", 3*14 - 9)
add("A bus ticket costs $4 and a train ticket costs $7. Omar buys 5 bus tickets and 3 train tickets. How much does he spend in dollars?", 5*4 + 3*7)
add("A garden has 6 rows of tulips with 18 tulips in each row. Rabbits eat a third of the tulips. How many tulips are left?", 6*18 - (6*18)//3)
add("Mei reads 23 pages on Monday and twice as many on Tuesday. On Wednesday she reads 15 pages. How many pages does she read in the three days?", 23 + 2*23 + 15)
add("A box holds 12 pencils. A school orders 35 boxes and hands out 290 pencils. How many pencils are left?", 12*35 - 290)
add("Tomas earns $16 an hour. He works 7 hours on Saturday and 5 hours on Sunday. He spends $40 on a jacket. How many dollars does he have left from what he earned?", 16*(7+5) - 40)
add("A water tank holds 840 litres. It is filled to one quarter, and then 95 more litres are added. How many litres are in the tank now?", 840//4 + 95)
add("Lena has 5 more stickers than Ravi. Ravi has 3 times as many stickers as Ana. Ana has 11 stickers. How many stickers does Lena have?", 3*11 + 5)
add("A farmer collects 27 eggs a day for 2 weeks. He sells them in cartons of 6. How many full cartons can he fill?", (27*14)//6)
add("A shop sells notebooks for $3 each or a pack of 5 for $12. Kwame needs 20 notebooks. How many dollars does he save by buying packs instead of single notebooks?", 20*3 - (20//5)*12)
add("A cinema has 18 rows of 24 seats. On Friday, 3 rows are closed for repairs and 260 tickets are sold. How many open seats are empty?", (18-3)*24 - 260)
add("Hana runs 4 kilometres every weekday and 9 kilometres on Saturday. She rests on Sunday. How many kilometres does she run in 3 weeks?", 3*(5*4 + 9))
add("A recipe needs 250 grams of flour for 10 cookies. Jamal wants to make 34 cookies. How many grams of flour does he need?", 250*34//10)
add("A library had 1,250 books. It bought 340 new books and gave away 175 old ones. How many books does it have now?", 1250 + 340 - 175)
add("Sofia saves $35 every week. After 9 weeks she buys a bike for $210. How many dollars does she have left?", 35*9 - 210)
add("A train travels 72 kilometres per hour for 3 hours and then 60 kilometres per hour for 2 hours. How many kilometres does it travel?", 72*3 + 60*2)
add("Diego has 48 marbles. He gives a quarter of them to his sister and then buys 13 more. How many marbles does he have?", 48 - 48//4 + 13)
add("A classroom has 7 tables with 4 chairs each and 3 tables with 6 chairs each. How many chairs are there?", 7*4 + 3*6)
add("An orchard has 15 apple trees. Each tree gives 42 apples. The owner keeps 80 apples and sells the rest in bags of 10. How many bags does he sell?", (15*42 - 80)//10)
add("Aiko's phone plan costs $25 a month plus $2 for every gigabyte over 10 gigabytes. In March she uses 17 gigabytes. How many dollars is her bill?", 25 + 2*(17-10))
add("A parking lot has 9 levels with 45 spaces each. On Monday, 312 cars are parked. How many spaces are free?", 9*45 - 312)
add("Rosa buys 4 kilograms of rice at $3 per kilogram and 6 kilograms of potatoes at $2 per kilogram. She pays with a $50 note. How much change does she get in dollars?", 50 - (4*3 + 6*2))
add("A painter needs 3 litres of paint for each room. A house has 8 rooms and paint comes in 5-litre cans. How many cans does he need to buy?", -(-(3*8)//5))
add("Kofi is 4 years older than his brother. In 6 years, his brother will be 19. How old is Kofi now?", (19-6) + 4)
add("A bakery makes 360 rolls. It sells 45% of them in the morning and 90 in the afternoon. How many rolls are left?", 360 - 360*45//100 - 90)
add("Nina walks her dog 3 times a day for 20 minutes each time. How many hours does she spend walking her dog in a week?", 3*20*7//60)
add("A theatre sells adult tickets for $12 and child tickets for $7. On Sunday it sells 85 adult tickets and 120 child tickets. How many dollars does it take in?", 85*12 + 120*7)
add("Ibrahim's garden is 14 metres long and 9 metres wide. He puts a fence around it, with a 2-metre gate that needs no fence. How many metres of fence does he need?", 2*(14+9) - 2)
add("A school trip has 156 students. Each bus holds 40 students. How many buses are needed?", -(-156//40))
add("Chen has $500. He spends one fifth on books and $120 on clothes. How many dollars does he have left?", 500 - 500//5 - 120)

json.dump(P, open("ood_problems.json", "w"), indent=1)
print(len(P), [p["answer"] for p in P])

# Few-shot arithmetic: 4 solved examples in a fixed format, then the target.
shots = "3+4=7\n12-5=7\n6*7=42\n45/9=5\n"
single = ["8+9", "23+48", "15*6", "72-38", "9*12", "144/12", "250+175", "16*8", "91-47", "63/7", "125*4", "1000-275"]
multi = ["2+2*8", "4*125-2", "7-55", "2*(9+360)", "165/7", "7/13*(60-24-10)", "10*6.50+6*6", "6000-950-300", "80-32-24-24",
         "3*4+5", "20-3*4", "(8+4)*3"]
multi_shots = "3+4*2=11\n(5+1)*3=18\n20-6/2=17\n9*2-4=14\n"
arith = [{"kind": "single", "prompt": shots + e + "=", "expression": e, "answer": eval(e)} for e in single]
arith += [{"kind": "multi", "prompt": multi_shots + e + "=", "expression": e, "answer": eval(e)} for e in multi]
json.dump(arith, open("fewshot_arithmetic.json", "w"), indent=1)
print(len(arith))
