# Layer 27 MLP neuron 937: atlas on the intact model

- Gate (overfit-2): keeps below p2.3 (-1.230) and above p98.3 (+0.636); replaces values between with the median.
- Percentiles are of the neuron's calibration activations (WikiText-2 train). Token in ⟦ ⟧; ⏎ is a newline.

| source | below lo | between | above hi |
| --- | ---: | ---: | ---: |
| general text (100030 tokens) | 1931 (1.9%) | 96500 (96.5%) | 1599 (1.6%) |
| code (HumanEval) (14964 tokens) | 1424 (9.5%) | 12330 (82.4%) | 1210 (8.1%) |

## Below p2.3 (kept, low tail)

### lowest values (12)

| value | source | context |
| ---: | --- | --- |
| p0.0 (-63.375) | HumanEval/38 | # split string to groups. Each of length 3. ⏎     groups = [s[(3 * i):⟦min⟧((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)] |
| p0.0 (-57.750) | HumanEval/38 | # split string to groups. Each of length 3. ⏎     groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in⟦ range⟧((len(s) + 2) // 3)] |
| p0.0 (-52.031) | HumanEval/50 | """ ⏎     return "".join([⟦chr⟧(((ord(ch) - 5 - ord("a")) % 26) + ord("a")) for ch in s]) |
| p0.0 (-51.594) | HumanEval/38 | # split string to groups. Each of length 3. ⏎     groups = [⟦s⟧[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)] |
| p0.0 (-36.938) | HumanEval/21 | max_num = max(numbers) ⏎     return [⟦num⟧ / (max_num - min_num) for num in numbers] |
| p0.0 (-35.250) | HumanEval/38 | # split string to groups. Each of length 3. ⏎     groups = [s[(3 * i):⟦min⟧((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)] |
| p0.0 (-32.656) | HumanEval/87 | Given lst, and integer x, find integers x in the list, ⏎     and return list of⟦ tuples⟧, [(x1, y1), (x2, y2) ...] such that |
| p0.0 (-32.219) | HumanEval/38 | # cycle elements in each group. Unless group has fewer elements than 3. ⏎     groups⟦ =⟧ [(group[1:] + group[0]) if len(group) == 3 else group for group in groups] |
| p0.0 (-31.609) | HumanEval/1 | >>> separate_paren_groups('( ) (( )) (( )( ))') ⏎     ['()', '(())',⟦ '⟧(()())'] |
| p0.0 (-29.609) | HumanEval/87 | and return list of tuples, [(x1, y1), (x2, y2) ...] such that ⏎     each tuple⟦ is⟧ a coordinate - (row, columns), starting with 0. |
| p0.0 (-29.250) | HumanEval/32 | -0.5 ⏎     >>> round(find_zero([-6, 11, -6, 1]), 2) # (x - ⟦1⟧) * (x - 2) * (x - 3) = -6 + 11x - 6x^2 + x^3 |
| p0.0 (-27.875) | HumanEval/50 | """ ⏎     return "".join([⟦chr⟧(((ord(ch) + 5 - ord("a")) % 26) + ord("a")) for ch in s]) |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p1.5 (-1.380) | HumanEval/74 | total_match([], []) �� [] ⏎     total_match(['hi', 'admin'], ['hI', 'Hi']) �⟦�⟧ ['hI', 'Hi'] |
| p1.0 (-1.517) | wikitext | On 25 February 1941 , he made a flight north to reconnoitre⟦ Tim⟧or , Ambon , and Babo in Dutch New Guinea for potential use by the RAAF in any Pacific conflict . |
| p0.5 (-1.897) | wikitext | Character designer⟦ R⟧aita Honjou and composer Hitoshi Sakimoto both returned from previous entries , along with Valkyria Chronicles II director Takeshi Ozawa . |
| p0.4 (-3.654) | HumanEval/71 | if a + b > c and a + c > b and b + c > a: ⏎         return (a * b * c⟦)⟧ / (4 * math.sqrt(a ** 2 + b ** 2 - c ** 2)) |
| p1.2 (-1.461) | wikitext | original scenario was written Kazuki Yamanobe , while the script was written by Hiroyuki Fujii , Koichi Majima , Kishiko⟦ Miy⟧agi , Seiki Nagakawa and Takayuki Shouji . |
| p0.5 (-1.778) | wikitext | In 2003 this was taken a step further when the European Aviation Safety Agency (⟦ E⟧ASA ) was established as the central EU regulator , taking over responsibility for legislating airworthiness and environmental regulation from the national authorities . |
| p0.7 (-1.664) | HumanEval/0 | given threshold. ⏎     >>> has_close_elements([1.0, 2.0, 3.0],⟦ ⟧0.5) |
| p0.5 (-2.449) | HumanEval/49 | 1 ⏎     >>> modp(3,⟦ ⟧11) |
| p0.5 (-2.348) | wikitext | Shown below are several of the most successful catalysts along with the yields and enantiomeric excess for their use in synthesis of ( E ) -stilb⟦ene⟧ oxide . |
| p1.7 (-1.342) | HumanEval/78 | For num = "AB" the output should be 1. ⏎     For num = "1077E" the output should be⟦ ⟧2. |
| p1.4 (-1.395) | wikitext | Shiva 's attendant , the skeleton @-@ like⟦ B⟧hringi , is seated at his feet . |
| p0.0 (-24.938) | HumanEval/87 | and return list of tuples, [(x1, y1), (x2, y2) ...] such that ⏎     each⟦ tuple⟧ is a coordinate - (row, columns), starting with 0. |

## Between (replaced)

### nearest the median (12)

| value | source | context |
| ---: | --- | --- |
| p50.0 (-0.078) | wikitext | Egyptian texts⟦ list⟧ the names of many deities whose nature is unknown and make vague , indirect references to other gods who are not even named . |
| p50.0 (-0.078) | wikitext | His name figures prominently in the Northern Territory , commemor⟦ated⟧ by Lake Eaton in Central Australia , Eaton Place in the Darwin suburb of Karama , Charles Eaton Drive on the approach to Darwin International Airport , and the Charles Moth Eaton Saloon Bar in the Tennant Creek Goldfields Hotel . |
| p50.0 (-0.078) | wikitext | In the 188⟦0⟧s , the federal government began closing many small arsenals around the country in favor of smaller ones built near railroads for quick deployment . |
| p50.0 (-0.078) | wikitext | In keeping with this belief , the names of deities often relate⟦ to⟧ their roles or origins . |
| p50.0 (-0.078) | wikitext | icki and Marian Piechała ) , the ghettos , and even from inside the concentration camps ( Jan Maria Gisges , Halina Gołczowa , Zofia Górska ( Romanowiczowa ) , Tadeusz Hołuj , Kazimierz Andrzej Jaworski and⟦ Marian⟧ Kubicki ) . |
| p50.0 (-0.078) | wikitext | On September 25 , 2001 , Jordan announced his return to the NBA to play for the Washington Wizards , indicating his intention to donate his salary as a player to a relief effort for the victims of the September⟦ ⟧11 , 2001 attacks . |
| p50.0 (-0.078) | wikitext | The average cost per hour to fly such aircraft⟦ has⟧ been estimated to be £ 133 , compared to an estimated £ 77 per hour for gliders , and a reported £ 35 per hour for microlights . |
| p50.0 (-0.078) | wikitext | Three days later , on March 28 , goaltender Steve Mason was⟦ injured⟧ in the morning skate when a shot from Colton Gillies hit him in the mask . |
| p50.0 (-0.078) | wikitext | Notable items plundered by the Nazis included the Altar of Veit Stoss and paintings⟦ by⟧ Raphael , Rembrandt , Leonardo da Vinci , Canaletto and Bacciarelli . |
| p50.0 (-0.078) | wikitext | Books by Tadeusz Borowski , Adolf Rudnicki , Henryk Grynberg , Miron Białoszewski , Hanna Krall and others ; films , including those by Andrzej Wajda⟦ (⟧ A Generation , Kanał , Ashes and Diamonds , Lotna , A Love in Germany , Korczak , Katyń ) ; TV series ( Four Tank Men and a Dog and Stakes Larger than Life ) ; music ( Powstanie Warszawskie ) ; and even comic books – all of these diverse works have reflected those times . |
| p50.0 (-0.078) | wikitext | In October 2001 , Stansfield 's⟦ performances⟧ for Elmore impressed Yeovil Town manager Gary Johnson to sign him . |
| p50.0 (-0.078) | wikitext | By⟦ this⟧ time , the German battlecruisers were steaming south to draw the British ships toward the main body of the High Seas Fleet . |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p14.1 (-0.460) | wikitext | During his first season in the NBA , Jordan averaged 28 @.@ ⟦2⟧ ppg on 51 @.@ 5 % shooting . |
| p18.6 (-0.352) | wikitext | When play resumed , Jordan received the inbound pass , drove to the basket , and hit a shot over several Jazz defenders , cutting the Utah lead to 86⟦ –⟧ 85 . |
| p93.9 (+0.229) | wikitext | Pope Urban VIII had it enclosed and it was subsequently decorated with long sequences of fres⟦coes⟧ painted between 1580 and 1582 by Simon Lagi and the two Flemish artists Paul and Matthijs Bril . |
| p46.0 (-0.096) | wikitext | the British Microlight Aircraft Association and the Light⟦ Aircraft⟧ Association ) have obtained a standing over @-@ flight permission for Permit to Fly aircraft within their area of interest with some European countries , notably France . |
| p18.0 (-0.362) | wikitext | Casey signed a writ on May 13 , 1991 , declaring November 5 the date for a special election and temporarily appointing Harris Wofford to fill Heinz⟦ '⟧s now @-@ vacant seat . |
| p91.0 (+0.147) | wikitext | Markgraf and her two sisters had⟦ sunk⟧ in deeper water than the other capital ships , which made any salvage attempt more difficult . |
| p21.9 (-0.294) | wikitext | As an armed Gallian force invading the Empire just following the two nations '⟦ cease⟧ @-@ fire would certainly wreck their newfound peace , Kurt decides to once again make his squad the Nameless , asking Crowe to list himself and all under his command as killed @-@ in @-@ action . |
| p81.2 (+0.022) | wikitext | Originally written a pop song , they converted it as a Christmas song to fit the album 's theme , describing it⟦ as⟧ a crossover between Eartha Kitt 's " Santa Baby " ( 1953 ) and Madonna 's " Material Girl " ( 1984 ) . |
| p36.1 (-0.152) | wikitext | Either way , it certainly emerged through contact with continental Europe , probably as a result of centuries of interaction between Mesolithic⟦ people⟧ living in south @-@ east Britain and Linear Pottery culture ( LBK ) communities in north @-@ eastern France . |
| p71.9 (-0.013) | wikitext | Green , Instructor in Survey⟦ at⟧ Brompton , to conduct a survey of the monument in August 1892 . |
| p84.8 (+0.054) | wikitext | Under pressure from Mallory to engage the blockading ships , Tattnall⟦ attempted⟧ to engage them before any ironclads arrived on 5 January 1863 , but army engineers could not clear the obstacles blocking the channel in a timely manner , despite early coordination being made by Tattnall to do so . |
| p82.5 (+0.031) | wikitext | He confessed ; " I⟦ like⟧ the ending , you know , I like the big heavy part and I always say , ‘ Let 's put the heavy ending at the end of " Chemical Warfare " and just do the last half . |

## Above p98.3 (kept, high tail)

### highest values (12)

| value | source | context |
| ---: | --- | --- |
| p100.0 (+40.281) | wikitext | The novel is a combination of fact and fiction .⟦ Bl⟧ending together these two elements is important in any historical novel , but especially in The Feast of the Goat because Vargas Llosa chose to narrate an actual event through the minds of both real and fictional characters . |
| p100.0 (+28.969) | wikitext | All institutions of the dismantled Polish state , including the⟦ L⟧wów University , were closed , then reopened , mostly with new Russian directors . |
| p100.0 (+28.484) | wikitext | Laid down on 18 October 1913 at the Rossud Dockyard as Admiral Lazarev for the Imperial Russian Navy as a cruiser of the Svet⟦l⟧ana class , she was launched on 8 June 1916 . |
| p100.0 (+26.062) | wikitext | " I started to see human beings as little⟦ l⟧onesome , water based , pink meat , " he explained , " life forms pushing air through themselves and making noises that the other little pieces of meat seemed to understand . |
| p99.9 (+24.797) | wikitext | They are made of precious materials ; their flesh is gold , their bones are silver , and their hair is⟦ l⟧apis lazuli . |
| p99.9 (+24.453) | wikitext | The substitution pattern can influence the ease of preparation for the reagents ( typically from the sulfonium halide , e.g.⟦ trim⟧ethylsulfonium iodide ) and overall reaction rate in various ways . |
| p99.9 (+24.422) | HumanEval/38 | # split string to groups. Each of length 3. ⏎     groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len⟦(s⟧) + 2) // 3)] |
| p99.9 (+24.375) | wikitext | Fey 's mother , who was born in Piraeus , Greece , is the daughter of Greek immigrants :⟦ V⟧asiliki Kourelakou , Fey 's maternal grandmother , left Petrina , Laconia , Greece on her own , arriving in the United States in February 1921 . |
| p99.9 (+23.000) | HumanEval/50 | """ ⏎     return "".join([chr(((ord⟦(ch⟧) - 5 - ord("a")) % 26) + ord("a")) for ch in s]) |
| p99.9 (+22.391) | wikitext | Reactions of sulfur ylides with ketones and aldehydes to form⟦ ep⟧oxides are by far the most common application of the Johnson – Corey – Chaykovsky reaction . |
| p99.9 (+21.828) | wikitext | The Johnson – Corey – Chaykovsky reaction ( sometimes referred to as the Corey – Chaykovsky reaction or CCR ) is a chemical reaction used in organic chemistry for the synthesis of⟦ ep⟧oxides , aziridines , and cyclopropanes . |
| p99.9 (+21.453) | wikitext | James Wisniewski made his Columbus debut , Ryan⟦ Joh⟧ansen and John Moore scored their first career NHL goals and Grant Clitsome had a career @-@ high three assists . |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p98.3 (+0.647) | wikitext | It was written during Carey and Wake '⟦s⟧ first recording session together . |
| p99.2 (+0.947) | HumanEval/47 | l.sort() ⏎     n⟦ =⟧ len(l) |
| p99.0 (+0.731) | wikitext | ⟦ Many⟧ university professors , as well as teachers , lawyers , artists , writers , priests and other members of the Polish intelligentsia were arrested and executed , or transported to concentration camps , during operations such as AB @-@ Aktion . |
| p98.3 (+0.648) | HumanEval/78 | a hexadecimal number as a string and counts the number of hexadecimal  ⏎     digits that are⟦ primes⟧ (prime number, or a prime, is a natural number |
| p99.5 (+1.398) | wikitext | For addition of sulfur ylides to enones , higher 1⟦ @⟧,@ 4 @-@ selectivity is typically obtained with sulfoxonium reagents than with sulfonium reagents . |
| p99.0 (+0.727) | HumanEval/32 | raise ValueError("xs must have largest non zero coefficient") ⏎     if xs[⟦8⟧] < 0: |
| p99.6 (+4.871) | HumanEval/8 | return (0, 1) ⏎     return (sum(numbers), numbers[⟦0⟧] * sum_product(numbers[1:])) |
| p99.4 (+1.257) | HumanEval/49 | 2 ⏎     >>> modp(0, 10⟦1⟧) |
| p99.1 (+0.940) | HumanEval/78 | """ ⏎     return sum(1 for c in num if c in "2357BDF" and int(c) in [2, 3, 5, 7⟦,⟧ 11, 13, 17]) |
| p99.2 (+1.060) | HumanEval/0 | """ ⏎     for⟦ i⟧ in range(len(numbers) - 1): |
| p99.4 (+1.344) | HumanEval/11 | """ ⏎     return ''.join([str(int(a[i]) ^ int(b⟦[i⟧])) for i in range(len(a))]) |
| p99.5 (+2.539) | HumanEval/89 | # Your code here ⏎     alphabet⟦ =⟧ 'abcdefghijklmnopqrstuvwxyz' |
