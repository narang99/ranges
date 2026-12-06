# Layer 27 MLP neuron 1940: atlas on the intact model

- Gate (overfit-2): keeps below p4.0 (-0.225) and above p96.1 (+0.208); replaces values between with the median.
- Percentiles are of the neuron's calibration activations (WikiText-2 train). Token in ⟦ ⟧; ⏎ is a newline.

| source | below lo | between | above hi |
| --- | ---: | ---: | ---: |
| general text (100030 tokens) | 3512 (3.5%) | 92513 (92.5%) | 4005 (4.0%) |
| code (HumanEval) (14964 tokens) | 513 (3.4%) | 12331 (82.4%) | 2120 (14.2%) |

## Below p4.0 (kept, low tail)

### lowest values (12)

| value | source | context |
| ---: | --- | --- |
| p0.0 (-62.812) | wikitext | Townsend cited Front Line Assembly , Grotus , and⟦ S⟧amael 's Passage as influences . |
| p0.0 (-59.688) | wikitext | McKay got his fellow Democrat , New Hampshire Senator Charles⟦ Ath⟧erton , to introduce the bill to authorize the gold dollar and the double eagle in the Senate on February 1 , 1849 — Atherton was chairman of the Senate Finance Committee . |
| p0.0 (-59.656) | wikitext | As all profits from Polish cinemas were officially directed toward German war production , attendance was discouraged by the Polish underground ; a famous underground slogan declared : " Tylko świnie⟦ s⟧iedzą w kinie " ( " Only pigs attend the movies " ) . |
| p0.0 (-56.969) | wikitext | Reviewing for HitFix , Melinda Newman gave the album an " A " rating , praising Clarkson 's vocal performances and noting that she and Kurstin " have clearly studied legendary Christmas albums of yore — most notably⟦ S⟧pector 's A Christmas Gift For You and Andy Williams ' Merry Christmas — to lovingly recreate Christmas standards , as well as craft new ones in the image of those sets . |
| p0.0 (-52.219) | HumanEval/50 | """ ⏎     return "".join([chr(((ord(ch) + 5 - ord("a⟦"))⟧ % 26) + ord("a")) for ch in s]) |
| p0.0 (-48.812) | wikitext | liusz Kleiner , Jan Kott , Jalu Kurek , Karol Kuryluk , Leopold Lewin , Anatol Mikułko , Jerzy Pański , Leon Pasternak , Julian Przyboś , Jerzy Putrament , Jerzy Rawicz , Adolf Rudnicki , Włodzimierz Słobodnik , Włodzimierz Sokorski , Elżbieta Szemplińska , Anatol Stern , Julian Stryjkowski , Lucjan⟦ S⟧zenwald , Leopold Tyrmand , Wanda Wasilewska , Stanisław Wasilewski , Adam Ważyk , Aleks |
| p0.0 (-46.688) | wikitext | Other writers working abroad included Jan Lechoń , Antoni⟦ S⟧łonimski , Kazimierz Wierzyński and Julian Tuwim . |
| p0.0 (-44.656) | wikitext | deusz Łopalewski , Juliusz Kleiner , Jan Kott , Jalu Kurek , Karol Kuryluk , Leopold Lewin , Anatol Mikułko , Jerzy Pański , Leon Pasternak , Julian Przyboś , Jerzy Putrament , Jerzy Rawicz , Adolf Rudnicki , Włodzimierz Słobodnik , Włodzimierz Sokorski , Elżbieta Szemplińska , Anatol Stern , Julian⟦ S⟧tryjkowski , Lucjan Szenwald , Leopold Tyrmand , Wanda Wasilewska , Stanisław Wasilewski , Adam Ważyk , Aleks |
| p0.0 (-43.969) | wikitext | In addition to publication of news ( from intercepted Western radio transmissions ) , there were hundreds of underground publications dedicated to politics , economics , education , and literature ( for example ,⟦ S⟧ztuka i Naród ) . |
| p0.0 (-43.312) | wikitext | Each wall has large carvings of⟦ Sh⟧iva , each more than 5 metres ( 16 ft ) in height . |
| p0.0 (-42.906) | wikitext | carbonaria may be confused in the field include Aleuria , Caloscypha , Melastiza , and⟦ S⟧owerbyella . |
| p0.0 (-42.750) | HumanEval/32 | """ ⏎     if len(xs⟦)⟧ % 2 != 0: |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p1.4 (-0.574) | wikitext | The introduction of the de Havilland DH⟦.⟧60 Moth in 1925 revolutionised light aviation , and the Royal Aero Club , recognising the " vital necessity of promoting civil flying " , formed the Light Aeroplane Club scheme . |
| p3.5 (-0.258) | HumanEval/78 | """ ⏎     return sum(1 for c in num if c in "235⟦7⟧BDF" and int(c) in [2, 3, 5, 7, 11, 13, 17]) |
| p1.5 (-0.543) | wikitext | In the 1992 – 93 season , despite a 32 @.@ 6⟦ p⟧pg , 6 @.@ 7 rpg and 5 @.@ 5 apg campaign , Jordan 's streak of consecutive MVP seasons ended as he lost the award to his friend Charles Barkley . |
| p3.8 (-0.241) | HumanEval/7 | """ Filter an input list of strings only for ones that contain given substring ⏎     >>> filter_by⟦_sub⟧string([], 'a') |
| p0.2 (-22.688) | wikitext | " In March 2012 , Fernandez turned vegetarian for a 40 @-@ day period to observe Lent , a period from⟦ Ash⟧ Wednesday to Holy Saturday . |
| p4.0 (-0.227) | HumanEval/7 | def filter_by_substring(strings⟦:⟧ List[str], substring: str) -> List[str]: |
| p1.3 (-0.623) | wikitext | In April 1929 , he coordinated the Air Force 's part in the search for aviators Keith Anderson and Bob Hitchcock , missing in their aircraft the Kookaburra while themselves⟦ looking⟧ for Charles Kingsford Smith and Charles Ulm , who had force landed the Southern Cross in north Western Australia during a flight from Sydney . |
| p3.5 (-0.261) | wikitext | He is⟦ also⟧ honoured with a display at the Northern Territory Parliament , and a National Trust memorial at Tennant Creek Airport . |
| p2.7 (-0.333) | wikitext | Saprang⟦ '⟧s ally , Defence Ministry Deputy Permanent Secretary Admiral Bannawit Kengrien , called Saprang 's transfer a " demotion " and a " punishment . |
| p0.9 (-0.839) | wikitext | He scored⟦ more⟧ than 30 points in every game of the series , including 40 or more points in 4 consecutive games . |
| p1.2 (-0.659) | HumanEval/8 | def⟦ sum⟧_product(numbers: List[int]) -> Tuple[int, int]: |
| p4.0 (-0.228) | wikitext | " Thus , it has furthermore been suggested that Early Neolithic people entered into the⟦ tom⟧bs – which doubled as temples or shrines – to perform rituals that would honour the dead and ask for their assistance . |

## Between (replaced)

### nearest the median (12)

| value | source | context |
| ---: | --- | --- |
| p50.0 (-0.001) | wikitext | By early February , the game sold 102 @,@⟦ ⟧779 units , coming in second overall to The Last Story for the Wii . |
| p50.0 (-0.001) | wikitext | Wood argued⟦ that⟧ police had harassed him and infringed his right to privacy by photographing him . |
| p50.0 (-0.001) | wikitext | Such rituals coex⟦isted⟧ with private offerings and prayers , and all three were accepted means of obtaining divine help . |
| p50.0 (-0.001) | wikitext | Due⟦ to⟧ various political circumstances , very limited progress has been made . |
| p50.0 (-0.001) | wikitext | At the back of the portico are three chambers ; the central one⟦ has⟧ an altar and a water channel ( pranalika ) , though the Linga is lost . |
| p50.0 (-0.001) | wikitext | Numerous figures are seen above Shiva : the god Vishnu , riding his mount Garuda , to his left ; a skeleton @-@ figure ; and in⟦ a⟧ recess , Parvati 's mount , a tiger is |
| p50.0 (-0.001) | wikitext | While Kurstin , who used to play in a⟦ jazz⟧ band , took influences from A Charlie Brown Christmas by the Vince Guaraldi Trio and A Christmas Gift for You by Phil Spector as his inspirations , which resulted to the album 's Wall of Sound resonance . |
| p50.0 (-0.001) | wikitext | He soon assembled a band under the name , and released⟦ the⟧ critically acclaimed City in 1997 . |
| p50.0 (-0.001) | wikitext | Earlier in 1797 , Pius VI gave approval to placing a⟦ Latin⟧ inscription Specula Vaticana at the entrance to the upper part of the tower , which was implemented by Cardinal Zelada with plans to enhance the instrumentation system in the tower 's observatory . |
| p50.0 (-0.001) | wikitext | Between 1925 and 1939 around 6⟦0⟧ flying clubs were started , and more than 5 @,@ 000 pilots were trained . |
| p50.0 (-0.001) | wikitext | Fey might⟦ be⟧ the best Weekend Update anchor who ever did it . |
| p50.0 (-0.001) | wikitext | They have subsequently appeared together in several commercials for MCI⟦ .⟧ Jordan also made an appearance in the music video of Michael Jackson 's " Jam " ( 1992 ) . |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p94.1 (+0.118) | wikitext | Three of the RAAF 's five " ancient " DH.9 biplanes went down in the search — though all crews escaped injury — including Eaton 's , which experienced what he labelled " a good crash "⟦ on⟧ 21 April near Tennant Creek after the engine 's pistons melted . |
| p36.8 (-0.005) | wikitext | Eaton and his⟦ fellow⟧ commissioners believed that the ceasefire was serving the Dutch as a cover for further penetration of republican enclaves . |
| p39.8 (-0.003) | wikitext | Many Polish works of art created since the war have centered on⟦ events⟧ of the war . |
| p83.5 (+0.025) | wikitext | Other Polish writers , however , rejected the Soviet persuasions and instead published underground : Jadwiga Czechowiczówna , Jerzy Hordyński , Jadwiga Gamska @-@ Łempicka , Herminia Naglerowa , Beata Obertyńska , Ostap Ortwin , Tadeusz Peiper , Teodor Parnicki⟦ ,⟧ Juliusz Petry . |
| p28.5 (-0.011) | wikitext | Whereas most male gods have red skin and most goddesses are yellow — the same⟦ colors⟧ used to depict Egyptian men and women — some are given unusual , symbolic skin colors . |
| p37.4 (-0.005) | wikitext | In 1⟦9⟧41 , German policy evolved further , calling for the complete destruction of the Polish people , whom the Nazis regarded as " subhumans " ( Untermenschen ) . |
| p10.1 (-0.074) | wikitext | In 2006 , Fey worked on a movie script for Paramount⟦ Pictures⟧ , which was to feature Sacha Baron Cohen , by the name of Curly Oxide and Vic Thrill , based loosely on the true story of a Hasidic rock musician . |
| p10.5 (-0.071) | wikitext | The International Air Transport Association ( IATA ) found that there were many spots in the passenger terminal where checked passengers can meet people who have not passed through security checks and could receive⟦ unchecked⟧ objects and then carry them on board aircraft . |
| p12.3 (-0.056) | wikitext | Nine , the product of three and three , represents a multitude , so the Egyptians called several large groups " enneads " , or sets of nine , even if they had⟦ more⟧ than nine members . |
| p90.5 (+0.059) | wikitext | In proposing his plan for a mint and a coinage system , Secretary of the Treasury Alexander Hamilton in 1791 proposed that the⟦ one⟧ @-@ dollar denomination be struck both as a gold coin , and as one of silver , representative of the two metals which he proposed be made legal tender . |
| p15.0 (-0.041) | wikitext | On 17 November 2010 , the Fitwatch website returned , hosted on a web server outside of⟦ the⟧ UK . |
| p22.8 (-0.019) | wikitext | " Despite Jordan 's previous success as an endorser , he has made an effort not to be included in Charlotte '⟦s⟧ marketing campaigns . |

## Above p96.1 (kept, high tail)

### highest values (12)

| value | source | context |
| ---: | --- | --- |
| p100.0 (+125.250) | wikitext | The CAA estimates that between 1996 and 2006 the number of new professional pilots following the⟦ uns⟧ponsored training route rose from 48 per cent to 59 per cent . |
| p100.0 (+104.250) | wikitext | Nevertheless , the Type 2 gold dollar ( as it came to be known ) proved⟦ uns⟧atisfactory as the mints had difficulty in striking the new coin so that all details were brought out . |
| p100.0 (+85.250) | wikitext | 110 Squadron , which operated Martinsyde G.100 " Elephant " fighters out of⟦ S⟧edgeford , defending London against Zeppelin airships . |
| p100.0 (+78.312) | wikitext | Fingal was cut down to her main deck and large wooden⟦ s⟧ponsons were built out from the sides of her hull to support her casemate . |
| p100.0 (+63.656) | wikitext | The⟦ fl⟧otilla had advanced as far south as Brindisi in southeastern Italy when news of the successful breakout reached Vienna . |
| p100.0 (+62.594) | wikitext | The panel is⟦ fl⟧anked by door keepers . |
| p100.0 (+58.438) | wikitext | The central Shiva relief Trimurti is located on the south wall and is⟦ fl⟧anked by Ardhanarisvara ( a half @-@ man , half @-@ woman representation of Shiva ) on its left and Gangadhara to its right , which denotes the River Ganges ' descent from Shiva 's matted locks . |
| p100.0 (+58.406) | wikitext | Each door is⟦ fl⟧anked by two dvarapalas ( gate keepers ) . |
| p100.0 (+57.469) | wikitext | SMS Zrínyi ( " His Majesty 's ship Zrínyi " ) was a Radetzky @-@ class pre @-@ dreadnought battleship ( Schl⟦achts⟧chiff ) of the Austro @-@ Hungarian Navy ( K.u.K. |
| p100.0 (+57.469) | wikitext | She served with the Second Division of the Austro @-@ Hungarian Navy 's battleships and⟦ sh⟧elled Senigallia as part of the bombardment of the key seaport of Ancona , Italy , during May 1915 . |
| p100.0 (+55.281) | wikitext | The west wall depicts the Ashta @-@ Matrikas ( eight mother goddesses ) ,⟦ fl⟧anked by Kartikeya and Ganesha , the sons of Shiva . |
| p100.0 (+52.750) | wikitext | However , neither of Jordan 's final two seasons resulted in a playoff appearance for the Wizards , and Jordan was often⟦ uns⟧atisfied with the play of those around him . |

### random tokens in this range (12)

| value | source | context |
| ---: | --- | --- |
| p97.9 (+0.410) | wikitext | The most significant point of the treaty was that Porfirio⟦ D⟧íaz , and his vice president , Ramón Corral , resign and that de la Barra , acting as interim president organize free elections as soon as possible . |
| p96.1 (+0.208) | HumanEval/68 | arr.sort(key=lambda x: x.value) ⏎     arr = [x for x in arr if x.value % ⟦2⟧ == 0] |
| p97.1 (+0.297) | HumanEval/87 | """ ⏎     You are given a⟦ ⟧2 dimensional data, as a nested lists, |
| p99.1 (+1.070) | wikitext | The Bulls entered the 1989 – 90 season as a team on the rise , with their core group of Jordan and young improving players like Scott⟦ie⟧ Pippen and Horace Grant , and under the guidance of new coach Phil Jackson . |
| p99.0 (+0.946) | HumanEval/73 | Given an array arr of integers, find the minimum number of elements that ⏎     need to be changed to make the array palind⟦rom⟧ic. A palindromic array is an array that |
| p97.1 (+0.292) | wikitext | Despite being injured at the time , the acquisition of McEl⟦hin⟧ney was believed to give Columbus the flexibility to trade Curtis Sanford . |
| p99.1 (+1.258) | HumanEval/88 | Note: ⏎     *⟦ don⟧'t change the given array. |
| p98.9 (+0.792) | wikitext | The Germans were especially active in the destruction of Jewish culture in Poland ;⟦ nearly⟧ all of the wooden synagogues there were destroyed . |
| p98.4 (+0.555) | wikitext | Of the 21 @,@ 000 civil aircraft registered in the UK , 96⟦ per⟧ cent are engaged in GA operations , and annually the GA fleet accounts for between 1 @.@ 25 and 1 @.@ 35 million hours flown . |
| p99.5 (+6.555) | wikitext | Limantour , who broadly agreed with⟦ Est⟧añol , had the support of the Mexican financiers , who feared the downgrading of Mexican international credit and a general economic crisis as a result of ongoing social unrest , as well as that of the large landowners who were willing to come to terms with Madero if it would put an end to the agrar |
| p97.3 (+0.324) | wikitext | For addition of sulfur⟦ y⟧lides to enones , higher 1 @,@ 4 @-@ selectivity is typically obtained with sulfoxonium reagents than with sulfonium reagents . |
| p98.6 (+0.625) | wikitext | Television ratings in particular increased only during his time in the league , and Finals ratings have not returned to the level reached during his last championship @-@ winning season .⟦  ⏎ ⟧ |
